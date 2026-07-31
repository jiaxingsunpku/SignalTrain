"""
SUMO交通监控Dashboard - 后端API服务器

提供RESTful API接口供前端调用
"""

import os
import sys
import json
import pickle
import logging
import yaml
from flask import Flask, jsonify, send_from_directory, request
from flask_cors import CORS
from pathlib import Path

# 路径基准必须使用绝对路径，避免从 dashboard 目录启动时把 PROJECT_ROOT 误判为 dashboard。
DASHBOARD_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = DASHBOARD_ROOT.parent

from integration.junction_agent import JunctionManager
from simulation_manager import SimulationManager
from dashboard_tools import (
    get_training_controller,
    get_data_controller,
    get_models_controller,
    get_comparison_controller,
    get_continual_learning_controller,
)

# 导入适配器（用于加载网络数据）
sys.path.insert(0, str(PROJECT_ROOT))
from adapter import ConfigConverter, load_network_from_trainer, save_network_data_cache, load_network_data_cache


logger = logging.getLogger(__name__)


# 加载配置文件
def load_config():
    """加载配置文件"""
    config_path = DASHBOARD_ROOT / "config.json"
    
    if config_path.exists():
        with open(config_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    else:
        print("[Server] 警告：config.json不存在，使用默认配置")
        return {
            "server": {"host": "0.0.0.0", "port": 8081, "debug": False},
            "map": {
                "directory": "cache",
                "default_map": "81",
                "netdata_filename": "netdata.pkl"
            },
            "dashboard": {
                "title": "交通信控系统",
                "auto_refresh": False,
                "refresh_interval": 5000
            }
        }

# 加载配置
config = load_config()


class NoisyPollingLogFilter(logging.Filter):
    """Hide noisy frontend polling access logs from Werkzeug."""

    QUIET_PATHS = (
        '/api/simulation/realtime',
        '/api/debug/agents',
        '/api/tools/continual-learning/status',
        '/api/tools/continual-learning/logs',
        '/api/tools/continual-learning/batches',
    )

    def filter(self, record):
        message = record.getMessage()
        return not any(path in message for path in self.QUIET_PATHS)


def configure_http_request_logging():
    """过滤前端高频轮询接口的访问日志，保留其他服务日志。"""
    werkzeug_logger = logging.getLogger('werkzeug')
    if not any(isinstance(f, NoisyPollingLogFilter) for f in werkzeug_logger.filters):
        werkzeug_logger.addFilter(NoisyPollingLogFilter())

# 创建Flask应用
app = Flask(__name__, 
            static_folder='static',
            template_folder='templates')

if config.get('api', {}).get('enable_cors', True):
    CORS(app)  # 允许跨域

# 全局路口管理器
junction_manager = JunctionManager()

# 路径配置
MAP_DIR = DASHBOARD_ROOT / config['map']['directory']
AGENT_DEBUG_LOG = DASHBOARD_ROOT / 'debug_logs' / 'agent_debug.jsonl'

# 全局仿真管理器
simulation_manager = SimulationManager(PROJECT_ROOT)

# 全局工具控制器（延迟初始化）
training_controller = None
data_controller = None
models_controller = None
comparison_controller = None
continual_learning_controller = None


def write_agent_debug(event, payload=None, source='server'):
    """把智能体调试事件写入独立 jsonl 文件，避免污染主程序输出。"""
    try:
        AGENT_DEBUG_LOG.parent.mkdir(parents=True, exist_ok=True)
        record = {
            'timestamp': __import__('datetime').datetime.now().isoformat(timespec='seconds'),
            'source': source,
            'event': event,
            'payload': payload or {}
        }
        with open(AGENT_DEBUG_LOG, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + '\n')
    except Exception as exc:
        logger.debug(f"写入智能体调试日志失败: {exc}")


# ========== 静态文件路由 ==========

@app.route('/')
def index():
    """主页"""
    return send_from_directory('templates', 'index.html')


@app.route('/static/<path:path>')
def serve_static(path):
    """静态资源"""
    return send_from_directory('static', path)


# ========== API路由 ==========

@app.route('/api/debug/agents', methods=['POST'])
def write_frontend_agent_debug():
    """接收前端智能体调试事件，统一写入独立日志文件。"""
    try:
        data = request.get_json(silent=True) or {}
        write_agent_debug(
            data.get('event', 'frontend-agent-debug'),
            data.get('payload', {}),
            source='frontend'
        )
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 200

@app.route('/api/config', methods=['GET'])
def get_config():
    """
    获取前端配置
    
    Returns:
        {
            "dashboard": {...},  # Dashboard配置
            "map": {...},        # 地图配置
            "success": true
        }
    """
    try:
        # 只返回前端需要的配置
        frontend_config = {
            "dashboard": config.get("dashboard", {}),
            "map": {
                "default_map": config['map'].get('default_map', '81'),
                "directory": config['map'].get('directory', 'cache')
            }
        }
        
        return jsonify({
            "config": frontend_config,
            "success": True
        })
    
    except Exception as e:
        return jsonify({
            "error": str(e),
            "success": False
        }), 500

@app.route('/api/network', methods=['GET'])
def get_network():
    """
    获取网络数据
    
    Returns:
        {
            "network_data": {...},  # 网络数据
            "junction_count": int,   # 路口数量
            "success": true
        }
    """
    try:
        active_manager = _get_runtime_junction_manager() or junction_manager

        if active_manager.network_data is None:
            # 尝试加载默认地图
            print("[API] 网络数据未初始化，尝试加载默认地图...")
            default_map = load_default_network_data()
            if default_map:
                print(f"[API] 默认地图加载成功，正在初始化路口管理器...")
                active_manager.initialize_from_network_data(default_map)
                print(f"[API] 路口管理器初始化完成，共 {len(active_manager.junctions)} 个路口")
            else:
                print(f"[API] 错误：未找到地图文件在 {MAP_DIR}")
                return jsonify({
                    "error": f"网络数据未加载，地图目录: {MAP_DIR}",
                    "success": False
                }), 404
        
        # 转换network_data中的set为list（JSON可序列化）
        network_data_json = convert_sets_to_lists(active_manager.network_data)
        
        return jsonify({
            "network_data": network_data_json,
            "junction_count": len(active_manager.junctions),
            "manager_source": _get_junction_manager_source(active_manager),
            "current_map": _get_manager_map_name(active_manager),
            "success": True
        })
    
    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        print(f"[API] 网络数据加载失败:")
        print(error_trace)
        return jsonify({
            "error": str(e),
            "traceback": error_trace,
            "success": False
        }), 500


@app.route('/api/junctions/summary', methods=['GET'])
def get_junctions_summary():
    """
    获取所有路口的摘要信息
    
    Returns:
        {
            "summaries": [
                {
                    "junction_id": str,
                    "position": [x, y],
                    "junction_type": str,
                    "congestion_level": float,
                    ...
                },
                ...
            ],
            "count": int,
            "success": true
        }
    """
    try:
        active_manager = _get_runtime_junction_manager() or junction_manager
        summaries = active_manager.get_all_summaries()
        
        return jsonify({
            "summaries": summaries,
            "count": len(summaries),
            "manager_source": _get_junction_manager_source(active_manager),
            "current_map": _get_manager_map_name(active_manager),
            "success": True
        })
    
    except Exception as e:
        return jsonify({
            "error": str(e),
            "success": False
        }), 500


@app.route('/api/junctions/<junction_id>', methods=['GET'])
def get_junction_detail(junction_id):
    """
    获取指定路口的详细信息
    
    Args:
        junction_id: 路口ID
    
    Returns:
        {
            "junction": {
                "junction_id": str,
                "position": [x, y],
                "incoming_lanes": {...},
                "outgoing_lanes": {...},
                "traffic_light": {...},
                "metrics": {...},
                ...
            },
            "success": true
        }
    """
    try:
        manager = _get_active_junction_manager(junction_id)
        
        if manager.network_data is None:
            return jsonify({
                "success": False,
                "message": "路口数据未加载，请先加载地图"
            }), 200
        
        agent = manager.get_junction(junction_id)
        
        if agent is None:
            return jsonify({
                "success": False,
                "message": f"路口 {junction_id} 不存在"
            }), 200
        
        # 获取状态数据
        state_dict = agent.get_state_dict()
        
        return jsonify({
            "junction": state_dict,
            "success": True
        })
    
    except Exception as e:
        print(f"[API] 获取路口详情失败: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            "success": False,
            "message": f"服务器错误: {str(e)}"
        }), 200


@app.route('/api/junctions/<junction_id>/update', methods=['POST'])
def update_junction_data(junction_id):
    """
    更新路口数据（供外部系统调用）
    
    POST Body:
        {
            "lane_data": {
                "lane_id": {
                    "vehicle_count": int,
                    "mean_speed": float,
                    "occupancy": float,
                    "halting_count": int
                },
                ...
            },
            "traffic_light": {
                "phase_state": str,           # 信号灯状态字符串
                "phase_duration": float,      # 当前相位已持续时间（秒）
                "next_switch_time": float     # 距离下次可能切换的时间（秒）
            }
        }
    """
    try:
        agent = junction_manager.get_junction(junction_id)
        
        if agent is None:
            return jsonify({
                "error": f"路口 {junction_id} 不存在",
                "success": False
            }), 404
        
        data = request.get_json()
        
        # 更新车道数据
        if "lane_data" in data:
            for lane_id, lane_info in data["lane_data"].items():
                agent.update_lane_data(
                    lane_id=lane_id,
                    vehicle_count=lane_info.get("vehicle_count", 0),
                    mean_speed=lane_info.get("mean_speed", 0.0),
                    occupancy=lane_info.get("occupancy", 0.0),
                    halting_count=lane_info.get("halting_count", 0)
                )
        
        # 更新信号灯状态
        if "traffic_light" in data:
            tl_data = data["traffic_light"]
            agent.update_traffic_light(
                phase_state=tl_data.get("phase_state", ""),
                phase_duration=tl_data.get("phase_duration", 0.0),
                next_switch_time=tl_data.get("next_switch_time", 0.0)
            )
        
        # 重新计算指标
        agent.calculate_metrics()
        
        return jsonify({
            "message": f"路口 {junction_id} 数据已更新",
            "success": True
        })
    
    except Exception as e:
        return jsonify({
            "error": str(e),
            "success": False
        }), 500


@app.route('/api/load-map', methods=['POST'])
def load_map():
    """
    加载地图数据
    
    POST Body:
        {
            "map_path": str  # 相对于map目录的路径
        }
    """
    try:
        data = request.get_json()
        map_path = data.get("map_path")
        
        if not map_path:
            return jsonify({
                "error": "缺少map_path参数",
                "success": False
            }), 400
        
        full_path = MAP_DIR / map_path
        
        if not full_path.exists():
            # 如果缓存不存在，尝试按路径首段作为地图名从 trainer 生成缓存。
            map_parts = Path(map_path).parts
            candidate_map = map_parts[0] if map_parts else Path(map_path).stem
            if candidate_map:
                try:
                    print(f"[API] 地图缓存不存在，尝试从 trainer 生成: {candidate_map}")
                    trainer_root = PROJECT_ROOT / 'trainer'
                    network_data = load_network_from_trainer(candidate_map, trainer_root)
                    save_network_data_cache(network_data, MAP_DIR / candidate_map / config['map']['netdata_filename'])
                    junction_manager.initialize_from_network_data(network_data)

                    return jsonify({
                        "message": f"地图加载成功: {candidate_map}",
                        "junction_count": len(junction_manager.junctions),
                        "success": True
                    })
                except Exception as load_error:
                    print(f"[API] 从 trainer 生成地图失败: {load_error}")

            return jsonify({
                "error": f"地图文件不存在: {map_path}",
                "success": False
            }), 404
        
        # 加载网络数据
        if full_path.suffix == '.pkl':
            with open(full_path, 'rb') as f:
                network_data = pickle.load(f)
        elif full_path.suffix == '.json':
            with open(full_path, 'r', encoding='utf-8') as f:
                network_data = json.load(f)
        else:
            return jsonify({
                "error": "不支持的文件格式，仅支持.pkl和.json",
                "success": False
            }), 400
        
        # 初始化路口管理器
        junction_manager.initialize_from_network_data(network_data)
        
        return jsonify({
            "message": f"地图加载成功: {map_path}",
            "junction_count": len(junction_manager.junctions),
            "success": True
        })
    
    except Exception as e:
        return jsonify({
            "error": str(e),
            "success": False
        }), 500


@app.route('/api/maps', methods=['GET'])
def list_maps():
    """
    列出所有可用的地图
    
    Returns:
        {
            "maps": [
                {
                    "name": str,
                    "path": str,
                    "size": int
                },
                ...
            ]
        }
    """
    try:
        maps = []
        
        if MAP_DIR.exists():
            for item in MAP_DIR.iterdir():
                if item.is_dir():
                    # 查找目录中的.pkl文件
                    for pkl_file in item.glob('*.pkl'):
                        relative_path = pkl_file.relative_to(MAP_DIR)
                        maps.append({
                            "name": str(relative_path),
                            "path": str(relative_path),
                            "size": pkl_file.stat().st_size
                        })
        
        return jsonify({
            "maps": maps,
            "count": len(maps),
            "success": True
        })
    
    except Exception as e:
        return jsonify({
            "error": str(e),
            "success": False
        }), 500


# ========== 辅助函数 ==========

def convert_sets_to_lists(obj):
    """
    递归转换对象中的所有set为list，使其可JSON序列化
    """
    if isinstance(obj, set):
        return list(obj)
    elif isinstance(obj, dict):
        return {k: convert_sets_to_lists(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_sets_to_lists(item) for item in obj]
    else:
        return obj


def load_default_network_data():
    """
    加载默认网络数据
    
    优先从缓存加载，如果缓存不存在，则通过适配器从 trainer 加载并缓存。
    """
    # 优先使用环境变量，其次使用配置文件
    default_map = os.environ.get('SUMO_MAP_NAME', config['map']['default_map'])
    netdata_filename = config['map']['netdata_filename']
    
    # 缓存路径
    cache_path = MAP_DIR / default_map / netdata_filename
    
    # 1. 尝试从缓存加载
    if cache_path.exists():
        try:
            print(f"[Server] 从缓存加载地图: {cache_path}")
            return load_network_data_cache(cache_path)
        except Exception as e:
            print(f"[Server] 缓存加载失败: {e}，尝试从 trainer 重新加载...")
    
    # 2. 从 trainer 通过适配器加载
    try:
        print(f"[Server] 从 trainer 加载地图: {default_map}")
        trainer_root = PROJECT_ROOT / 'trainer'
        network_data = load_network_from_trainer(default_map, trainer_root)
        
        # 保存到缓存
        save_network_data_cache(network_data, cache_path)
        print(f"[Server] 地图数据已缓存到: {cache_path}")
        
        return network_data
        
    except Exception as e:
        print(f"[Server] 从 trainer 加载失败: {e}")
        import traceback
        traceback.print_exc()
    
    # 3. 尝试查找其他可用的缓存地图
    if MAP_DIR.exists():
        print(f"[Server] 在 {MAP_DIR} 目录查找其他缓存地图...")
        for item in MAP_DIR.iterdir():
            if item.is_dir():
                netdata_path = item / netdata_filename
                if netdata_path.exists():
                    try:
                        print(f"[Server] 找到并加载缓存地图: {netdata_path}")
                        return load_network_data_cache(netdata_path)
                    except:
                        continue
    
    print(f"[Server] 错误：无法加载地图数据")
    return None


# ========== 仿真控制API ==========

@app.route('/api/simulation/start', methods=['POST'])
def start_simulation():
    """启动SUMO仿真"""
    try:
        data = request.get_json() or {}
        config_type = data.get('config', 'maxpressure')
        sim_name = data.get('sim_name')  # 可选：指定场景名称
        
        # 提取其他参数（如 simlen, nogui 等）
        overrides = {k: v for k, v in data.items() if k not in ['config', 'sim_name']}
        
        print(f"[Server] 收到启动仿真请求:")
        print(f"  配置: {config_type}")
        print(f"  场景: {sim_name if sim_name else '(使用当前地图)'}")
        if overrides:
            print(f"  参数覆盖: {overrides}")
        
        result = simulation_manager.start(config_type, sim_name, **overrides)

        if result.get('success') and simulation_manager.dashboard_controller:
            result['actual_map'] = getattr(simulation_manager.dashboard_controller.args, 'sim', sim_name)
            result['runtime_junction_count'] = len(simulation_manager.dashboard_controller.junction_manager.junctions)
        
        print(f"[Server] 仿真启动结果: {result}")
        
        return jsonify(result)
    
    except Exception as e:
        print(f"[Server] 启动仿真时出错: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'message': f'启动失败: {str(e)}'
        }), 500


@app.route('/api/simulation/stop', methods=['POST'])
def stop_simulation():
    """停止SUMO仿真"""
    try:
        print(f"[Server] 收到停止仿真请求")
        
        result = simulation_manager.stop()
        
        print(f"[Server] 仿真停止结果: {result}")
        
        return jsonify(result)
    
    except Exception as e:
        print(f"[Server] 停止仿真时出错: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'message': f'停止失败: {str(e)}'
        }), 500


@app.route('/api/simulation/status', methods=['GET'])
def get_simulation_status():
    """获取仿真状态"""
    try:
        status = simulation_manager.get_status()
        return jsonify(status)
    
    except Exception as e:
        return jsonify({
            'running': False,
            'error': str(e)
        }), 500


@app.route('/api/simulation/realtime', methods=['GET'])
def get_realtime_data():
    """获取实时仿真数据（路口状态、统计信息等）"""
    try:
        debug_junction_id = request.args.get('debug_junction')

        # 获取JunctionManager实例。集成模式下即使仿真刚结束，控制器里仍保留最后一帧路口状态。
        active_junction_manager = simulation_manager.get_junction_manager()

        if not simulation_manager.running and not active_junction_manager:
            if debug_junction_id:
                write_agent_debug('realtime-no-simulation', {
                    'debug_junction': debug_junction_id,
                    'simulation_running': simulation_manager.running
                })
            return jsonify({
                'success': False,
                'message': '仿真未运行'
            }), 200  # 返回200但success=False，避免前端报错

        if not active_junction_manager:
            if debug_junction_id:
                write_agent_debug('realtime-no-junction-manager', {
                    'debug_junction': debug_junction_id,
                    'simulation_running': simulation_manager.running
                })
            return jsonify({
                'success': False,
                'message': 'JunctionManager未初始化'
            }), 200  # 返回200但success=False
        
        # 获取所有路口的摘要信息
        junctions_summary = active_junction_manager.get_all_summaries()
        
        # 计算全局统计
        total_vehicles = sum(j.get('total_vehicles', 0) for j in junctions_summary)
        total_waiting = sum(j.get('total_halting', 0) for j in junctions_summary)
        
        # 计算平均速度（需要从所有路口获取完整数据）
        total_speed_sum = 0
        speed_count = 0
        for junction_id, junction_agent in active_junction_manager.get_all_junctions().items():
            if junction_agent.metrics.total_vehicles > 0:
                total_speed_sum += junction_agent.metrics.average_speed * junction_agent.metrics.total_vehicles
                speed_count += junction_agent.metrics.total_vehicles
        avg_speed = total_speed_sum / speed_count if speed_count > 0 else 0
        
        # 获取仿真状态（优先从Dashboard获取）
        dashboard_state = simulation_manager.get_dashboard_state()
        if dashboard_state:
            current_time = dashboard_state.get('simulation_time', 0)
            current_step = dashboard_state.get('current_step', 0)
            total_steps = dashboard_state.get('total_steps', 3600)
        else:
            sim_status = simulation_manager.get_status()
            current_time = sim_status.get('current_time', 0)
            current_step = current_time
            total_steps = 3600
        
        # 调试输出（每100步输出一次）
        if current_step % 100 == 0 and current_step > 0:
            congestion_levels = [j.get('congestion_level', 0) for j in junctions_summary]
            avg_congestion = sum(congestion_levels) / len(congestion_levels) if congestion_levels else 0
            print(f"[Server] API返回数据 - Step {current_step}: "
                  f"路口数={len(junctions_summary)}, 车辆数={total_vehicles}, "
                  f"平均拥堵度={avg_congestion:.3f}")
        
        simulation_status = {
            'running': simulation_manager.running,
            'current_time': current_time,
            'current_step': current_step,
            'total_steps': total_steps,
            'config': simulation_manager.config or 'unknown',
            'has_snapshot': bool(junctions_summary),
            'snapshot_source': 'running' if simulation_manager.running else 'last_runtime_snapshot'
        }

        if debug_junction_id:
            selected_summary = next(
                (item for item in junctions_summary if str(item.get('junction_id')) == str(debug_junction_id)),
                None
            )
            write_agent_debug('realtime-response', {
                'debug_junction': debug_junction_id,
                'manager_source': _get_junction_manager_source(active_junction_manager),
                'junction_count': len(junctions_summary),
                'selected_found': bool(selected_summary),
                'selected_summary': selected_summary,
                'simulation': simulation_status,
                'statistics': {
                    'total_vehicles': total_vehicles,
                    'total_waiting': total_waiting,
                    'avg_speed': round(avg_speed, 2)
                }
            })

        return jsonify({
            'success': True,
            'simulation': simulation_status,
            'statistics': {
                'total_vehicles': total_vehicles,
                'avg_speed': round(avg_speed, 2),
                'total_waiting': total_waiting,
                'active_junctions': len(junctions_summary)
            },
            'junctions': junctions_summary
        })
    
    except Exception as e:
        print(f"[Server] 获取实时数据时出错: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'message': f'服务器错误: {str(e)}'
        }), 200  # 返回200但success=False，避免前端频繁报错


@app.route('/api/simulation/output', methods=['GET'])
def get_simulation_output():
    """获取仿真输出日志"""
    try:
        lines = int(request.args.get('lines', 20))
        output = simulation_manager.get_recent_output(lines)
        return jsonify({
            'output': output
        })
    
    except Exception as e:
        return jsonify({
            'output': [],
            'error': str(e)
        }), 500


@app.route('/api/maps/list', methods=['GET'])
def get_available_maps():
    """获取可用的地图列表"""
    try:
        trainer_data_dir = PROJECT_ROOT / 'trainer' / 'data' / 'raw_data'
        sim_config_dir = PROJECT_ROOT / 'trainer' / 'configs' / 'sim'
        maps = []

        if not trainer_data_dir.exists():
            return jsonify({
                'success': True,
                'maps': [],
                'current_map': config['map'].get('default_map', '81'),
                'message': f'未找到训练路网目录: {trainer_data_dir}'
            })

        # 扫描 raw_data 目录下的所有地图
        for map_dir in trainer_data_dir.iterdir():
            if map_dir.is_dir():
                # 训练入口会检查 net、sumocfg、route 文件，同时需要对应的 sim 配置。
                map_id = map_dir.name
                required_files = [
                    map_dir / f'{map_id}.net.xml',
                    map_dir / f'{map_id}.sumocfg',
                    map_dir / f'{map_id}.rou.xml',
                    sim_config_dir / f'{map_id}.cfg',
                ]
                if all(path.exists() for path in required_files):
                    map_info = {
                        'id': map_id,
                        'name': _get_map_display_name(map_id),
                        'description': _get_map_description(map_id)
                    }
                    maps.append(map_info)
        
        # 按名称排序
        maps.sort(key=lambda x: x['id'])
        
        return jsonify({
            'success': True,
            'maps': maps,
            'current_map': config['map'].get('default_map', '81'),
            'message': '' if maps else f'未发现可训练路网，请检查目录: {trainer_data_dir}'
        })
    
    except Exception as e:
        logger.error(f"获取地图列表失败: {e}", exc_info=True)
        return jsonify({
            'success': False,
            'message': str(e)
        }), 500


def _get_map_display_name(map_id):
    """获取地图显示名称"""
    display_names = {
        '81': '81路口',
        'ezhou': '鄂州',
        'manhattan': 'Manhattan 28x7',
        'hangzhou': 'Hangzhou',
    }
    return display_names.get(map_id, map_id.upper())


def _get_map_description(map_id):
    """获取地图描述"""
    descriptions = {
        '81': 'LibSignal 默认测试场景',
        'ezhou': 'LibSignal PPO 迁移场景',
        'manhattan': '纽约曼哈顿 28x7 路网',
        'hangzhou': '杭州路网',
    }
    return descriptions.get(map_id, '自定义路网')


@app.route('/api/tools/agents/training-overview', methods=['GET'])
def get_agents_training_overview():
    """获取面向训练诊断的智能体列表和聚合信息。"""
    try:
        preferred_junction_id = request.args.get('junction_id')
        runtime_manager = _get_runtime_junction_manager()
        manager = runtime_manager or _get_active_junction_manager(preferred_junction_id)
        preferred_missing_in_runtime = bool(
            preferred_junction_id
            and runtime_manager
            and not runtime_manager.get_junction(preferred_junction_id)
        )
        if manager.network_data is None:
            return jsonify({
                'success': False,
                'message': '路口数据未加载，请先加载地图'
            }), 200

        network_data = manager.network_data or {}
        agents = []
        for junction_id, agent in sorted(manager.get_all_junctions().items(), key=lambda item: str(item[0])):
            agents.append(_build_training_agent_record(agent, network_data))

        trainable_agents = [agent for agent in agents if agent['is_trainable']]
        total_observation_features = sum(agent['observation_feature_count'] for agent in trainable_agents)
        total_incoming_lanes = sum(agent['incoming_lane_count'] for agent in trainable_agents)
        total_priority = sum(agent['sample_priority'] for agent in trainable_agents)

        model_summary = _get_model_inventory_summary()
        training_status = training_controller.get_training_status() if training_controller else {
            'is_training': False,
            'current_epoch': 0,
            'total_epochs': 0,
            'progress': 0
        }
        simulation_status = simulation_manager.get_status()
        if simulation_manager.get_junction_manager() is manager and agents:
            simulation_status = {
                **simulation_status,
                'has_snapshot': True,
                'snapshot_source': 'running' if simulation_status.get('running') else 'last_runtime_snapshot'
            }

        overview = {
            'current_map': _get_manager_map_name(manager),
            'total_agents': len(agents),
            'trainable_agents': len(trainable_agents),
            'context_agents': len(agents) - len(trainable_agents),
            'avg_incoming_lanes': round(total_incoming_lanes / len(trainable_agents), 2) if trainable_agents else 0,
            'avg_observation_features': round(total_observation_features / len(trainable_agents), 2) if trainable_agents else 0,
            'max_neighbors': max((agent['neighbor_count'] for agent in agents), default=0),
            'avg_sample_priority': round(total_priority / len(trainable_agents), 2) if trainable_agents else 0,
            'training_status': training_status,
            'simulation_status': simulation_status,
            'algorithm_profiles': _load_training_algorithm_profiles(),
            'model_summary': model_summary,
            'mappo_focus': {
                'name': 'MAPPO',
                'status': '规划优化核心',
                'note': '后续训练算法优化以集中式训练、分布式执行和多路口协同为重点'
            }
        }

        if preferred_junction_id:
            selected_agent = next(
                (agent for agent in agents if str(agent.get('junction_id')) == str(preferred_junction_id)),
                None
            )
            write_agent_debug('training-overview-response', {
                'preferred_junction': preferred_junction_id,
                'manager_source': _get_junction_manager_source(manager),
                'preferred_missing_in_runtime': preferred_missing_in_runtime,
                'current_map': overview['current_map'],
                'agents_count': len(agents),
                'selected_found': bool(selected_agent),
                'selected_agent': selected_agent,
                'simulation_status': simulation_status
            })

        return jsonify({
            'success': True,
            'overview': overview,
            'agents': agents
        })

    except Exception as e:
        logger.error(f"获取训练智能体列表失败: {e}", exc_info=True)
        return jsonify({
            'success': False,
            'message': str(e)
        }), 500


def _get_active_junction_manager(preferred_junction_id=None):
    """优先返回包含指定路口的管理器，否则使用仿真运行时管理器。"""
    sim_manager = simulation_manager.get_junction_manager()

    if preferred_junction_id:
        if sim_manager and sim_manager.get_junction(preferred_junction_id):
            return sim_manager
        if junction_manager.get_junction(preferred_junction_id):
            return junction_manager

    manager = sim_manager or junction_manager

    if manager.network_data is None:
        default_data = load_default_network_data()
        if default_data:
            manager.initialize_from_network_data(default_data)

    if preferred_junction_id and not manager.get_junction(preferred_junction_id):
        if junction_manager.get_junction(preferred_junction_id):
            return junction_manager

    return manager


def _get_runtime_junction_manager():
    """运行中或保留最近运行快照时，返回仿真管理器中的路口管理器。"""
    sim_manager = simulation_manager.get_junction_manager()
    if sim_manager and sim_manager.network_data is not None:
        return sim_manager
    return None


def _get_manager_map_name(manager):
    sim_manager = simulation_manager.get_junction_manager()
    if sim_manager is manager and simulation_manager.dashboard_controller:
        return getattr(simulation_manager.dashboard_controller.args, 'sim', None) or config['map'].get('default_map', '81')
    return os.environ.get('SUMO_MAP_NAME', config['map'].get('default_map', '81'))


def _get_junction_manager_source(manager):
    sim_manager = simulation_manager.get_junction_manager()
    if sim_manager is manager:
        return 'simulation_manager'
    if junction_manager is manager:
        return 'global_junction_manager'
    return type(manager).__name__ if manager else 'none'


def _build_training_agent_record(agent, network_data):
    """把路口状态转换成训练视角的智能体记录。"""
    junction_id = agent.junction_id
    inter_data = (network_data.get('inter') or {}).get(junction_id, {})
    incoming_lanes = list(agent.incoming_lanes.keys())
    outgoing_lanes = list(agent.outgoing_lanes.keys())
    incoming_edges = inter_data.get('incoming', []) or []
    outgoing_edges = inter_data.get('outgoing', []) or []
    neighbours = inter_data.get('neighbours') or agent.connected_junctions or []
    tls_index = inter_data.get('tlsindex') or {}
    tls_index_dir = inter_data.get('tlsindexdir') or {}
    movement_types = sorted({str(direction) for direction in tls_index_dir.values()})
    is_trainable = agent.junction_type == 'traffic_light' and bool(inter_data.get('have_tl', True))

    speed_limits = [
        lane.speed_limit
        for lane in list(agent.incoming_lanes.values()) + list(agent.outgoing_lanes.values())
        if lane.speed_limit
    ]
    lane_lengths = [
        lane.length
        for lane in list(agent.incoming_lanes.values()) + list(agent.outgoing_lanes.values())
        if lane.length
    ]

    action_dimension = len(incoming_edges) if is_trainable else 0
    observation_feature_count = len(incoming_lanes) + (action_dimension if is_trainable else 0)

    metrics = agent.metrics
    congestion = float(metrics.congestion_level or 0)
    sample_priority = round(
        float(metrics.total_vehicles or 0)
        + float(metrics.total_halting or 0) * 1.5
        + congestion * 10,
        2
    )

    return {
        'junction_id': junction_id,
        'position': agent.position,
        'junction_type': agent.junction_type,
        'is_active': agent.is_active,
        'is_trainable': is_trainable,
        'training_role': '策略训练智能体' if is_trainable else '环境上下文路口',
        'incoming_edge_count': len(incoming_edges),
        'outgoing_edge_count': len(outgoing_edges),
        'incoming_lane_count': len(incoming_lanes),
        'outgoing_lane_count': len(outgoing_lanes),
        'neighbor_count': len(neighbours),
        'neighbors': neighbours,
        'controlled_signal_count': len(tls_index),
        'movement_types': movement_types,
        'action_dimension_estimate': action_dimension,
        'observation_feature_count': observation_feature_count,
        'avg_speed_limit': round(sum(speed_limits) / len(speed_limits), 2) if speed_limits else 0,
        'avg_lane_length': round(sum(lane_lengths) / len(lane_lengths), 2) if lane_lengths else 0,
        'sample_priority': sample_priority,
        'priority_level': _get_training_priority_level(sample_priority, congestion),
        'recommendation': _get_agent_training_recommendation(is_trainable, congestion, len(incoming_lanes), len(neighbours)),
        'metrics': {
            'total_vehicles': metrics.total_vehicles,
            'average_speed': round(metrics.average_speed, 2),
            'average_occupancy': round(metrics.average_occupancy, 2),
            'total_halting': metrics.total_halting,
            'congestion_level': round(congestion, 3),
            'max_queue_length': metrics.max_queue_length,
            'last_update_time': metrics.last_update_time
        },
        'incoming_lanes': incoming_lanes,
        'outgoing_lanes': outgoing_lanes
    }


def _get_training_priority_level(sample_priority, congestion):
    if congestion >= 0.6 or sample_priority >= 20:
        return '高'
    if congestion >= 0.3 or sample_priority >= 8:
        return '中'
    return '低'


def _get_agent_training_recommendation(is_trainable, congestion, incoming_lane_count, neighbor_count):
    if not is_trainable:
        return '作为拓扑与交通流上下文保留，不直接参与策略更新'
    if congestion >= 0.6:
        return '建议作为高优先级样本观察，重点关注排队和延迟奖励'
    if incoming_lane_count >= 12 or neighbor_count >= 4:
        return '观测维度较高，适合作为多智能体协同训练样本'
    return '标准信号控制智能体，可用于常规策略训练'


def _get_model_inventory_summary():
    if not models_controller:
        return {
            'total': 0,
            'algorithm_counts': {}
        }

    result = models_controller.list_models({})
    models = result.get('models', []) if result.get('success') else []
    algorithm_counts = {}
    for model in models:
        algorithm = model.get('algorithm', 'unknown')
        algorithm_counts[algorithm] = algorithm_counts.get(algorithm, 0) + 1

    return {
        'total': len(models),
        'algorithm_counts': algorithm_counts
    }


def _load_training_algorithm_profiles():
    trainer_root = PROJECT_ROOT / 'trainer'
    config_dir = trainer_root / 'configs' / 'agents' / 'tsc'
    profiles = []

    for config_path in sorted(config_dir.glob('*.yml')):
        if config_path.name == 'base.yml' or config_path.name.endswith('_test.yml'):
            continue

        try:
            algorithm_config = _load_yaml_with_includes(config_path, trainer_root)
            model_config = algorithm_config.get('model', {})
            trainer_config = algorithm_config.get('trainer', {})
            logger_config = algorithm_config.get('logger', {})
            model_name = model_config.get('name', config_path.stem)

            profiles.append({
                'config_name': config_path.stem,
                'display_name': ConfigConverter.get_algorithm_display_name(model_name),
                'libsignal_agent': model_name,
                'train_model': bool(model_config.get('train_model', False)),
                'test_model': bool(model_config.get('test_model', False)),
                'graphic': bool(model_config.get('graphic', False)),
                'phase': bool(model_config.get('phase', False)),
                'one_hot': bool(model_config.get('one_hot', False)),
                'learning_rate': model_config.get('learning_rate'),
                'batch_size': model_config.get('batch_size'),
                'gamma': model_config.get('gamma'),
                'episodes': trainer_config.get('episodes'),
                'steps': trainer_config.get('steps'),
                'action_interval': trainer_config.get('action_interval'),
                'save_rate': logger_config.get('save_rate'),
                'role': '训练算法' if model_config.get('train_model', False) else '基线/推理'
            })
        except Exception as e:
            logger.warning(f"读取算法配置失败 {config_path}: {e}")

    return profiles


def _load_yaml_with_includes(config_path, trainer_root):
    with open(config_path, 'r', encoding='utf-8') as f:
        raw_config = yaml.safe_load(f) or {}

    includes = raw_config.pop('includes', []) or []
    if isinstance(includes, str):
        includes = [includes]

    merged = {}
    for include in includes:
        include_path = trainer_root / include
        if include_path.exists():
            merged = _deep_merge_config(merged, _load_yaml_with_includes(include_path, trainer_root))

    return _deep_merge_config(merged, raw_config)


def _deep_merge_config(base, override):
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge_config(result[key], value)
        else:
            result[key] = value
    return result


@app.route('/api/simulation/presets', methods=['GET'])
def get_simulation_presets():
    """获取可用的仿真预设"""
    try:
        print(f"[Server] 收到获取预设请求")
        
        presets = simulation_manager.sim_config.list_presets()
        current_map = simulation_manager.sim_config.get_current_map()
        
        print(f"[Server] 预设列表: {len(presets)} 个")
        for preset in presets:
            print(f"  - {preset['name']}: {preset['description']}")
        print(f"[Server] 当前地图: {current_map}")
        
        result = {
            'presets': presets,
            'current_map': current_map
        }
        
        return jsonify(result)
    
    except Exception as e:
        print(f"[Server] 获取预设失败: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'presets': [],
            'error': str(e)
        }), 500


# ========== 启动服务器 ==========

def main():
    """启动Dashboard服务器"""
    import argparse
    
    # 声明全局变量（必须在函数开始处）
    global config, MAP_DIR
    
    parser = argparse.ArgumentParser(description='SUMO交通监控Dashboard服务器')
    parser.add_argument('--host', type=str, default=config['server']['host'], 
                        help=f"监听地址（默认：{config['server']['host']}）")
    parser.add_argument('--port', type=int, default=config['server']['port'], 
                        help=f"监听端口（默认：{config['server']['port']}）")
    parser.add_argument('--debug', action='store_true', default=config['server']['debug'],
                        help='调试模式')
    parser.add_argument('--map', type=str, help='指定地图名称（如：81）')
    parser.add_argument('--config', type=str, help='指定配置文件路径')
    
    args = parser.parse_args()
    
    # 如果指定了配置文件，重新加载
    if args.config:
        config_path = Path(args.config)
        if config_path.exists():
            with open(config_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
            # 更新MAP_DIR
            MAP_DIR = DASHBOARD_ROOT / config['map']['directory']
            print(f"[Server] 使用配置文件: {config_path}")
        else:
            print(f"[Server] 警告：配置文件不存在: {config_path}，使用默认配置")
    
    print(f"[Server] 配置信息:")
    print(f"  - 地图目录: {MAP_DIR}")
    print(f"  - 默认地图: {config['map']['default_map']}")
    print(f"  - 数据文件: {config['map']['netdata_filename']}")
    
    # 预加载地图
    if args.map:
        # 命令行指定的地图
        map_path = MAP_DIR / args.map / config['map']['netdata_filename']
        if map_path.exists():
            print(f"[Server] 预加载指定地图: {map_path}")
            with open(map_path, 'rb') as f:
                network_data = pickle.load(f)
            junction_manager.initialize_from_network_data(network_data)
        else:
            print(f"[Server] 警告：指定的地图不存在: {map_path}")
            print(f"[Server] 尝试加载默认地图...")
            default_data = load_default_network_data()
            if default_data:
                junction_manager.initialize_from_network_data(default_data)
    else:
        # 加载默认地图
        default_data = load_default_network_data()
        if default_data:
            junction_manager.initialize_from_network_data(default_data)
    
    # 初始化工具控制器
    global training_controller, data_controller, models_controller, comparison_controller, continual_learning_controller
    training_controller = get_training_controller()()
    
    # 从配置文件读取TDengine配置
    tdengine_config = config.get('tdengine', {})
    tdengine_host = tdengine_config.get('host', 'localhost')
    tdengine_port = tdengine_config.get('port', 6060)
    data_controller = get_data_controller()(tdengine_host, tdengine_port)
    
    models_controller = get_models_controller()()
    comparison_controller = get_comparison_controller()()
    continual_learning_controller = get_continual_learning_controller()()
    
    print(f"\n[Server] ====================================")
    print(f"[Server] Dashboard服务器启动")
    print(f"[Server] 访问地址: http://{args.host}:{args.port}")
    print(f"[Server] 路口数量: {len(junction_manager.junctions)}")
    print(f"[Server] ====================================")
    print(f"[Server] 按 Ctrl+C 停止服务器\n")

    configure_http_request_logging()
    app.run(host=args.host, port=args.port, debug=args.debug)


# ========== 工具模块API路由 ==========

# 交通数据相关
@app.route('/api/tools/data/query', methods=['POST'])
def query_traffic_data():
    """查询交通数据"""
    try:
        query_params = request.json
        result = data_controller.query_data(query_params)
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/tools/data/analyze', methods=['POST'])
def analyze_traffic_data():
    """分析交通数据"""
    try:
        analysis_params = request.json
        result = data_controller.analyze_data(analysis_params)
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/tools/data/export', methods=['POST'])
def export_traffic_data():
    """导出交通数据"""
    try:
        export_params = request.json
        result = data_controller.export_data(export_params)
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/tools/data/statistics', methods=['GET'])
def get_data_statistics():
    """获取数据统计信息"""
    try:
        statistics = data_controller.get_data_statistics()
        return jsonify({'success': True, 'statistics': statistics})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/tools/data/tdengine-config', methods=['GET'])
def get_tdengine_config():
    """获取TDengine配置"""
    try:
        config = data_controller.get_tdengine_config()
        return jsonify({'success': True, 'config': config})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


# 模型管理相关
@app.route('/api/tools/models/list', methods=['GET'])
def list_models():
    """列出所有模型"""
    try:
        filters = request.args.to_dict()
        result = models_controller.list_models(filters)
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/tools/models/load', methods=['POST'])
def load_model():
    """加载模型"""
    try:
        model_id = request.json.get('model_id')
        result = models_controller.load_model(model_id)
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/tools/models/delete', methods=['POST'])
def delete_model():
    """删除模型"""
    try:
        model_id = request.json.get('model_id')
        result = models_controller.delete_model(model_id)
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/tools/models/info/<path:model_id>', methods=['GET'])
def get_model_info(model_id):
    """获取模型信息"""
    try:
        # Flask会自动URL解码
        result = models_controller.get_model_info(model_id)
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/tools/models/evaluate', methods=['POST'])
def evaluate_model():
    """评估模型"""
    try:
        model_id = request.json.get('model_id')
        eval_params = request.json.get('params', {})
        result = models_controller.evaluate_model(model_id, eval_params)
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/tools/models/file/<path:model_id>/<file_type>', methods=['GET'])
def get_model_file(model_id, file_type):
    """获取模型文件"""
    try:
        result = models_controller.get_model_file(model_id, file_type)
        if result['success']:
            file_path = result['file_path']
            if file_type == 'params':
                # 返回JSON内容
                import json
                with open(file_path, 'r') as f:
                    content = json.load(f)
                return jsonify({'success': True, 'content': content})
            elif file_type == 'metrics':
                # 返回图片文件
                from flask import send_file
                return send_file(file_path, mimetype='image/png')
        else:
            return jsonify(result), 404
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


# ==================== 训练工具相关 ====================

@app.route('/api/tools/training/start', methods=['POST'])
def start_training():
    """启动训练任务"""
    try:
        config = request.json
        result = training_controller.start_training(config)
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/tools/training/stop', methods=['POST'])
def stop_training():
    """停止训练任务"""
    try:
        result = training_controller.stop_training()
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/tools/training/status', methods=['GET'])
def get_training_status():
    """获取训练状态"""
    try:
        result = training_controller.get_training_status()
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/tools/training/logs', methods=['GET'])
def get_training_logs():
    """获取训练日志"""
    try:
        limit = request.args.get('limit', 100, type=int)
        logs = training_controller.get_training_logs(limit)
        return jsonify({'success': True, 'logs': logs})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


# ==================== 持续学习相关 ====================

@app.route('/api/tools/continual-learning/receive', methods=['POST'])
def receive_continual_learning_data():
    """接收前端推理系统推送的持续学习数据。"""
    try:
        payload = request.json or {}
        result = continual_learning_controller.receive_data(payload)
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/tools/continual-learning/batches', methods=['GET'])
def list_continual_learning_batches():
    """列出持续学习数据批次。"""
    try:
        limit = request.args.get('limit', 20, type=int)
        result = continual_learning_controller.list_batches(limit)
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/tools/continual-learning/update/start', methods=['POST'])
def start_continual_learning_update():
    """启动一次不含环境仿真的持续学习参数更新。"""
    try:
        config = request.json or {}
        result = continual_learning_controller.start_update(config)
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/tools/continual-learning/status', methods=['GET'])
def get_continual_learning_status():
    """获取持续学习模块状态。"""
    try:
        result = continual_learning_controller.get_status()
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/tools/continual-learning/logs', methods=['GET'])
def get_continual_learning_logs():
    """获取持续学习日志。"""
    try:
        limit = request.args.get('limit', 100, type=int)
        result = continual_learning_controller.get_logs(limit)
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/tools/continual-learning/push', methods=['POST'])
def push_continual_learning_update():
    """生成参数推送记录。"""
    try:
        config = request.json or {}
        result = continual_learning_controller.push_update(config)
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


# ==================== 对比实验相关 ====================

@app.route('/api/tools/comparison/start', methods=['POST'])
def start_comparison_experiment():
    """启动对比实验（创建并运行）"""
    try:
        config = request.json
        # 创建实验
        create_result = comparison_controller.create_experiment(config)
        if not create_result.get('success'):
            return jsonify(create_result), 500
        
        experiment_id = create_result.get('experiment_id')
        
        # 立即运行实验
        run_result = comparison_controller.run_experiment(experiment_id)
        if run_result.get('success'):
            return jsonify({
                'success': True,
                'message': '对比实验已启动',
                'experiment_id': experiment_id
            })
        else:
            return jsonify(run_result), 500
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/tools/comparison/create', methods=['POST'])
def create_experiment():
    """创建对比实验"""
    try:
        experiment_config = request.json
        result = comparison_controller.create_experiment(experiment_config)
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/tools/comparison/run', methods=['POST'])
def run_experiment():
    """运行对比实验"""
    try:
        experiment_id = request.json.get('experiment_id')
        result = comparison_controller.run_experiment(experiment_id)
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/tools/comparison/stop', methods=['POST'])
def stop_experiment():
    """停止对比实验"""
    try:
        experiment_id = request.json.get('experiment_id')
        result = comparison_controller.stop_experiment(experiment_id)
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/tools/comparison/status/<experiment_id>', methods=['GET'])
def get_experiment_status(experiment_id):
    """获取实验状态"""
    try:
        result = comparison_controller.get_experiment_status(experiment_id)
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/tools/comparison/results/<experiment_id>', methods=['GET'])
def get_experiment_results(experiment_id):
    """获取实验结果"""
    try:
        result = comparison_controller.get_experiment_results(experiment_id)
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/tools/comparison/chart/<path:filename>', methods=['GET'])
def get_experiment_chart(filename):
    """获取实验图表文件"""
    try:
        experiments_dir = DASHBOARD_ROOT / 'experiments'
        return send_from_directory(experiments_dir, filename)
    except Exception as e:
        logger.error(f"获取图表文件失败: {e}")
        return jsonify({'success': False, 'message': str(e)}), 404


@app.route('/api/tools/comparison/list', methods=['GET'])
def list_experiments():
    """列出所有实验"""
    try:
        result = comparison_controller.list_experiments()
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/tools/comparison/logs', methods=['GET'])
def get_comparison_logs():
    """获取对比实验日志"""
    try:
        limit = request.args.get('limit', 50, type=int)
        result = comparison_controller.get_experiment_logs(limit)
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/tools/comparison/export/<experiment_id>', methods=['GET'])
def export_comparison_results(experiment_id):
    """导出实验结果"""
    try:
        result = comparison_controller.export_results(experiment_id)
        if result.get('success'):
            file_path = result.get('file_path')
            return send_from_directory(
                os.path.dirname(file_path),
                os.path.basename(file_path),
                as_attachment=True
            )
        else:
            return jsonify(result), 404
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/tools/comparison/report', methods=['POST'])
def generate_experiment_report():
    """生成实验报告"""
    try:
        experiment_id = request.json.get('experiment_id')
        report_format = request.json.get('format', 'html')
        result = comparison_controller.generate_report(experiment_id, report_format)
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


if __name__ == '__main__':
    main()
