"""
LibSignal 训练系统适配器

将 LibSignal 训练系统封装为 Dashboard 期望的标准接口
"""

import os
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional

# 添加 trainer 到路径
TRAINER_ROOT = Path(__file__).parent.parent / 'trainer'
sys.path.insert(0, str(TRAINER_ROOT))

from .standard_interface import StandardSimulation, StandardSolver, StandardInterface, StandardArgs
from .config_converter import ConfigConverter

# LibSignal 相关导入（延迟导入，避免循环依赖）
_libsignal_imported = False
_import_error = None

def _import_libsignal():
    """延迟导入 LibSignal 模块"""
    global _libsignal_imported, _import_error
    
    if _libsignal_imported:
        return True
    
    try:
        # 切换到 trainer 目录（确保相对导入正确）
        original_dir = os.getcwd()
        os.chdir(TRAINER_ROOT)
        
        # 导入 LibSignal 组件
        global Registry, build_config, TSCEnv, Agent, World
        from common.registry import Registry
        from common.utils import build_config
        from environment import TSCEnv
        import agent as AgentModule
        import world as WorldModule
        import trainer as TrainerModule
        import task as TaskModule
        
        # 恢复工作目录
        os.chdir(original_dir)
        
        _libsignal_imported = True
        return True
        
    except Exception as e:
        _import_error = e
        return False


def create_libsignal_args(std_args: StandardArgs):
    """
    创建 LibSignal 参数对象
    
    Args:
        std_args: 标准化参数对象
        
    Returns:
        LibSignal 参数对象
    """
    return ConfigConverter.standard_to_libsignal(std_args)


class LibSignalSimulation(StandardSimulation):
    """
    LibSignal 仿真适配器
    
    封装 LibSignal 的 TSCEnv 和 World 对象，
    提供 Dashboard 期望的仿真接口。
    """
    
    def __init__(self, args: StandardArgs, nogui: bool = True):
        """
        初始化 LibSignal 仿真
        
        Args:
            args: 标准化参数对象
            nogui: 是否无GUI模式
        """
        # 导入 LibSignal
        if not _import_libsignal():
            raise ImportError(f"无法导入 LibSignal 模块: {_import_error}")
        
        self.std_args = args
        self.nogui = nogui
        
        # 转换为 LibSignal 参数
        self.libsignal_args = create_libsignal_args(args)
        
        # LibSignal 组件
        self.config = None
        self.world = None
        self.agents = None
        self.env = None
        self.metric = None
        
        # 状态标志
        self._initialized = False
        self._started = False
        self._interface = None
        self._signal_complete = False
        
        # 车辆生成器（LibSignal 在 World 内部管理）
        self._vehiclegen = None
        
        print(f"[LibSignalSimulation] 初始化完成: 场景={args.sim}, 算法={args.tsc}, GUI={'否' if nogui else '是'}")
    
    def gen_sim(self):
        """生成仿真环境（初始化 LibSignal 组件）"""
        if self._initialized:
            return
        
        print("[LibSignalSimulation] 开始生成仿真环境...")
        
        try:
            # 切换到 trainer 目录
            original_dir = os.getcwd()
            os.chdir(TRAINER_ROOT)
            
            # 1. 构建配置
            self.config, _ = build_config(self.libsignal_args)
            
            # 1.5 强制设置模型加载参数（Dashboard推理模式）
            if hasattr(self.libsignal_args, 'load_model'):
                self.config['model']['load_model'] = self.libsignal_args.load_model
                print(f"[LibSignalSimulation] 设置 load_model = {self.libsignal_args.load_model}")
            if hasattr(self.libsignal_args, 'test_model'):
                self.config['model']['test_model'] = self.libsignal_args.test_model
                print(f"[LibSignalSimulation] 设置 test_model = {self.libsignal_args.test_model}")
            if hasattr(self.libsignal_args, 'train_model'):
                self.config['model']['train_model'] = self.libsignal_args.train_model
                print(f"[LibSignalSimulation] 设置 train_model = {self.libsignal_args.train_model}")
            if hasattr(self.libsignal_args, 'load_episode'):
                self.config['trainer']['episodes'] = self.libsignal_args.load_episode
                print(f"[LibSignalSimulation] 设置 episodes (加载epoch) = {self.libsignal_args.load_episode}")
            
            # 测试模式：使用确定性策略（epsilon=0）
            if self.config['model'].get('test_model', False):
                self.config['model']['epsilon'] = 0.0
                print(f"[LibSignalSimulation] 测试模式：设置 epsilon = 0.0 (确定性策略)")
            
            # 2. 注册配置到 Registry
            from common import interface
            interface.Command_Setting_Interface(self.config)
            interface.Logger_param_Interface(self.config)
            interface.World_param_Interface(self.config)
            
            # 图模式（如果需要）
            if self.config['model'].get('graphic', False):
                param = Registry.mapping['world_mapping']['setting'].param
                roadnet_path = param['dir'] + param['roadnetFile']
                interface.Graph_World_Interface(roadnet_path)
            
            interface.Logger_path_Interface(self.config)
            interface.Trainer_param_Interface(self.config)
            interface.ModelAgent_param_Interface(self.config)
            
            # 3. 创建 Logger
            from utils.logger import setup_logging
            import logging
            self.logger = setup_logging(logging.INFO)
            
            # 4. 创建 World（SUMO仿真）
            world_name = self.config['command']['world']
            world_class = Registry.mapping['world_mapping'][world_name]
            
            world_param = Registry.mapping['world_mapping']['setting'].param
            # World 需要三个参数：SUMO配置文件路径、线程数、interface
            sumo_config_path = os.path.join('configs/sim', self.config['command']['network'] + '.cfg')
            thread_num = self.config['command'].get('thread_num', 4)
            interface_type = self.config['command'].get('interface', 'libsumo')
            
            self.world = world_class(
                sumo_config_path,
                thread_num,
                interface=interface_type
            )
            
            # 5. 创建 Agents
            agent_name = self.config['command']['agent']
            # 使用 Registry 中注册的 Agent 类
            agent_mapping = Registry.mapping['model_mapping']
            
            # 第一个 agent 初始化（会初始化所有 sub_agents）
            self.agents = []
            first_agent = agent_mapping[agent_name](self.world, 0)
            print(first_agent)
            
            # 计算需要的 agent 数量
            num_agent = int(len(self.world.intersections) / first_agent.sub_agents)
            self.agents.append(first_agent)
            
            # 创建其余 agents
            for i in range(1, num_agent):
                self.agents.append(agent_mapping[agent_name](self.world, i))
            
            # 6. 创建 Metrics
            from common.metrics import Metrics
            
            # 根据 delay_type 设置 metrics
            delay_type = self.config['command'].get('delay_type', 'apx')
            if delay_type == 'apx':
                lane_metrics = ['rewards', 'queue', 'delay']
                world_metrics = ['real avg travel time', 'throughput']
            else:
                lane_metrics = ['rewards', 'queue']
                world_metrics = ['delay', 'real avg travel time', 'throughput']
            
            self.metric = Metrics(
                lane_metrics,
                world_metrics,
                self.world,
                self.agents
            )
            
            # 7. 创建 TSCEnv
            self.env = TSCEnv(
                self.world,
                self.agents,
                self.metric
            )
            
            # 8. 如果是测试模式，加载预训练模型
            if self.config['model'].get('load_model', False):
                load_episode = self.config['trainer'].get('episodes', 200)
                print(f"[LibSignalSimulation] 准备加载模型: Epoch {load_episode}")
                
                # 检查agent是否支持模型加载
                if not hasattr(self.agents[0], 'load_model'):
                    print(f"[LibSignalSimulation] 警告: {self.config['command']['agent']} 不支持模型加载（可能是基准算法）")
                else:
                    # 加载所有agent的模型
                    try:
                        for idx, agent in enumerate(self.agents):
                            agent.load_model(load_episode)
                        print(f"[LibSignalSimulation] ✅ 模型加载成功: {len(self.agents)} 个 agents, Epoch {load_episode}")
                    except FileNotFoundError as e:
                        # 模型文件不存在，直接报错，不允许降级
                        raise FileNotFoundError(
                            f"❌ 模型加载失败！\n{str(e)}\n"
                            f"当前配置:\n"
                            f"  - 算法: {self.config['command']['agent']}\n"
                            f"  - 网络: {self.config['command']['network']}\n"
                            f"  - Epoch: {load_episode}\n"
                            f"  - 模型路径: {Registry.mapping['logger_mapping']['path'].path}\n"
                            f"⚠️  禁止降级到未训练模型，请检查上述配置是否正确。"
                        ) from e
                    except Exception as e:
                        raise RuntimeError(f"❌ 模型加载过程中发生异常: {e}") from e
            else:
                print(f"[LibSignalSimulation] 跳过模型加载 (load_model=False)")
            
            # 恢复工作目录
            os.chdir(original_dir)
            
            self._initialized = True
            print(f"[LibSignalSimulation] 仿真环境生成完成 (共 {len(self.world.intersections)} 个路口)")
            
        except Exception as e:
            os.chdir(original_dir)
            raise RuntimeError(f"生成仿真环境失败: {e}")
    
    def start(self):
        """启动仿真"""
        if not self._initialized:
            self.gen_sim()
        
        if self._started:
            return
        
        # LibSignal 的 reset 相当于 start
        self.env.reset()
        self._started = True
        print("[LibSignalSimulation] 仿真已启动")
    
    def sim_step(self):
        """执行一个仿真步骤"""
        if not self._started:
            raise RuntimeError("仿真未启动，请先调用 start()")
        
        # 推进 SUMO 仿真（根据 step_ratio 执行多步）
        for _ in range(self.world.step_ratio):
            self.world.eng.simulationStep()
        
        # 更新所有路口的观察数据
        for intersection in self.world.intersections:
            intersection.observe(self.world.step_length, self.world.max_distance)
        
        # 处理车辆进入和离开
        entering_v = self.world.eng.simulation.getDepartedIDList()
        exiting_v = self.world.eng.simulation.getArrivedIDList()
        
        # 每一步都输出车辆信息（调试用）
        if entering_v or exiting_v:
            print(f"[LibSignal] Step {self.world.run}: 进入 {len(entering_v)} 辆, 离开 {len(exiting_v)} 辆, "
                  f"当前在路网中 {len(self.world.inside_vehicles)} 辆")
        
        for v in entering_v:
            self.world.inside_vehicles.update({v: self.world.eng.simulation.getTime()})
        
        for v in exiting_v:
            if v in self.world.inside_vehicles:
                self.world.vehicles.update({v: self.world.eng.simulation.getTime() - self.world.inside_vehicles[v]})
                del self.world.inside_vehicles[v]
        
        # 更新world信息
        self.world._update_infos()
        self.world.vehicle_trajectory, self.world.vehicle_maxspeed = self.world.get_vehicle_trajectory()
        self.world.run += 1
    
    def update_netdata(self):
        """更新网络数据"""
        # LibSignal 在初始化时已经加载了网络数据
        # 这里不需要额外操作
        pass
    
    def update_travel_times(self):
        """更新通行时间统计"""
        # LibSignal 的 Metric 会自动更新统计数据
        # 这里可以触发指标计算
        if self.metric:
            # 更新指标（如果有实时计算需求）
            pass
    
    def set_interface(self, interface):
        """设置 Dashboard 接口"""
        self._interface = interface
    
    def close(self):
        """关闭仿真"""
        if self.world and self.world.eng:
            try:
                self.world.eng.close()
            except:
                pass
        self._started = False
        print("[LibSignalSimulation] 仿真已关闭")
    
    @property
    def current_time(self) -> float:
        """当前仿真时间"""
        if self._started and self.world and self.world.eng:
            try:
                # libsumo/traci 使用 simulation.getTime() 获取仿真时间
                return self.world.eng.simulation.getTime()
            except Exception:
                # 如果网络还未构建，返回0
                return 0.0
        return 0.0
    
    @property
    def vehiclegen(self):
        """车辆生成器对象（LibSignal 内部管理）"""
        return self._vehiclegen
    
    @property
    def signal_complete(self) -> bool:
        """信号更新是否完成"""
        return self._signal_complete
    
    @signal_complete.setter
    def signal_complete(self, value: bool):
        """设置信号更新完成标志"""
        self._signal_complete = value


class LibSignalSolver(StandardSolver):
    """
    LibSignal 算法求解器适配器
    
    封装 LibSignal 的 Agent 对象，
    提供 Dashboard 期望的算法接口。
    """
    
    def __init__(self, args: StandardArgs):
        """
        初始化 LibSignal 算法
        
        Args:
            args: 标准化参数对象
        """
        self.std_args = args
        self.agents = None  # 将在 Simulation.gen_sim() 时设置
        self._interface = None
    
    def set_interface(self, interface):
        """设置 Dashboard 接口"""
        self._interface = interface
        
        # 从 interface 获取 agents
        if hasattr(interface, 'sim') and hasattr(interface.sim, 'agents'):
            self.agents = interface.sim.agents
    
    def get_action(self, state: Any) -> Any:
        """
        获取动作（LibSignal 的 Agent 会自动决策）
        
        Args:
            state: 当前状态
            
        Returns:
            action: 控制动作
        """
        # LibSignal 的 Agent 在 get_action 时自动决策
        if self.agents:
            actions = []
            for agent in self.agents:
                # 获取观察和相位
                ob = agent.get_ob()
                phase = agent.get_phase()
                # 获取动作（test=True 表示推理模式）
                action = agent.get_action(ob, phase, test=True)
                actions.append(action)
            return actions
        return None
    
    def reset(self):
        """重置算法状态"""
        if self.agents:
            for agent in self.agents:
                if hasattr(agent, 'reset'):
                    agent.reset()


class LibSignalInterface(StandardInterface):
    """
    LibSignal Dashboard 接口适配器
    
    连接 LibSignal 仿真和算法的桥梁，
    负责数据流转和控制协调。
    """
    
    def __init__(self, sim: LibSignalSimulation, sys: LibSignalSolver, 
                 junction_manager, step_delay: float = 0.0):
        """
        初始化接口
        
        Args:
            sim: LibSignal 仿真对象
            sys: LibSignal 算法对象
            junction_manager: 路口管理器
            step_delay: 步骤延迟
        """
        self.sim = sim
        self.sys = sys
        self.junction_manager = junction_manager
        self.step_delay = step_delay
        
        # 订阅缓存
        self._subscription_cache = {
            'lane_data': {},
            'traffic_light_data': {},
            'vehicle_data': {}
        }
        
        # 缓存上次的动作，用于在 action_interval 内重复使用
        self._last_actions = None
        self._steps_since_last_action = 0
        
        # 从配置中获取 action_interval（默认10步）
        if sim.config and 'trainer' in sim.config:
            self._action_interval = sim.config['trainer'].get('action_interval', 10)
        else:
            self._action_interval = 10
        
        print(f"[LibSignalInterface] 初始化完成, action_interval={self._action_interval} 步")
        
        # 设置双向引用
        sys.set_interface(self)
    
    def signal_update(self):
        """
        信号更新（触发算法决策并应用）
        
        重要：为了保证信号灯的最小持续时间，只在 action_interval 的倍数步时才重新决策，
        其他时间重复使用上一次的动作。
        """
        # 标记开始更新
        self.sim.signal_complete = False
        
        try:
            # 1. 更新订阅缓存（从 LibSignal World 获取实时数据）
            self.update_subscription_cache()
            
            # 2. 判断是否需要重新决策
            # 使用 world.run 作为步数计数器（从0开始）
            should_make_decision = (self.sim.world.run % self._action_interval == 0)
            
            if should_make_decision:
                # 到达决策时刻，让每个 Agent 重新决策
                if self.sim.agents:
                    # CoLight agent 是多 agent 系统，每个 agent 控制多个路口
                    # 需要收集所有的 actions
                    all_actions = []
                    for agent in self.sim.agents:
                        # 获取观察
                        ob = agent.get_ob()
                        
                        # 获取当前相位
                        phase = agent.get_phase()
                        
                        # 获取动作（test=True 表示推理模式，不进行探索）
                        actions = agent.get_action(ob, phase, test=True)
                        
                        # CoLight agent 返回的是一个数组，表示它控制的所有路口的动作
                        if hasattr(actions, '__iter__'):
                            all_actions.extend(actions)
                        else:
                            all_actions.append(actions)
                    
                    # 缓存这次的动作
                    self._last_actions = all_actions
                    
                    if self.sim.world.run % 100 == 0:
                        print(f"[LibSignalInterface] Step {self.sim.world.run}: 重新决策，{len(all_actions)} 个路口")
            else:
                # 非决策时刻，重复使用上一次的动作
                all_actions = self._last_actions if self._last_actions is not None else []
            
            # 3. 应用动作到所有路口
            if all_actions:
                for i, action in enumerate(all_actions):
                    if i < len(self.sim.world.intersections):
                        intersection = self.sim.world.intersections[i]
                        intersection.pseudo_step(action)
            
            # 标记更新完成
            self.sim.signal_complete = True
            
        except Exception as e:
            print(f"[LibSignalInterface] 信号更新失败: {e}")
            import traceback
            traceback.print_exc()
            self.sim.signal_complete = True
            raise
    
    def get_netdata(self) -> Dict[str, Any]:
        """
        获取网络数据（Dashboard期望的格式）
        
        使用 network_data_loader 从 SUMO .net.xml 文件加载完整的网络数据
        
        Returns:
            网络数据字典，包含 inter, lane, edge, node 等键
        """
        if not self.sim.world:
            return {}
        
        # 使用缓存避免重复加载
        if hasattr(self, '_cached_netdata'):
            return self._cached_netdata
        
        # 从 network_data_loader 加载完整网络数据
        from pathlib import Path
        import sys
        import os
        
        # 添加 adapter 目录到 sys.path
        adapter_dir = Path(__file__).parent
        if str(adapter_dir) not in sys.path:
            sys.path.insert(0, str(adapter_dir))
        
        from network_data_loader import load_network_from_trainer
        
        # 获取场景名称
        network_name = self.sim.config['command']['network']
        
        # 加载完整的网络数据
        netdata = load_network_from_trainer(network_name)
        
        # 补充 LibSignal 特有的信息（如 phases）
        for intersection in self.sim.world.intersections:
            if intersection.id in netdata['inter']:
                # 添加 phases 信息
                netdata['inter'][intersection.id]['phases'] = intersection.phases
        
        # 缓存结果
        self._cached_netdata = netdata
        
        print(f"[get_netdata] 加载完整网络数据: {len(netdata.get('lane', {}))} 条车道, "
              f"{len(netdata.get('inter', {}))} 个路口")
        
        return netdata
    
    @property
    def subscription_cache(self) -> Dict[str, Any]:
        """订阅缓存"""
        return self._subscription_cache
    
    def update_subscription_cache(self):
        """更新订阅缓存（从 LibSignal World 获取实时数据）"""
        if not self.sim.world or not self.sim.world.eng:
            return
        
        eng = self.sim.world.eng
        
        # 更新车道数据（从 intersection.full_observation 获取）
        lane_data = {}
        total_vehicles_in_lanes = 0
        for intersection in self.sim.world.intersections:
            # 检查 full_observation 是否存在
            if intersection.full_observation is None:
                continue
                
            for lane in intersection.lanes:
                try:
                    obs = intersection.full_observation.get(lane, {})
                    vehicle_count = obs.get('lane_count', 0)
                    waiting_count = obs.get('lane_waiting_count', 0)
                    
                    # 调试：第一次输出观察数据
                    if self.sim.world.run == 1 and vehicle_count > 0:
                        print(f"[update_subscription_cache] 车道 {lane} 有 {vehicle_count} 辆车")
                    
                    total_vehicles_in_lanes += vehicle_count
                    
                    # 计算平均速度（如果有车辆）
                    if vehicle_count > 0:
                        # 从SUMO获取车道平均速度
                        try:
                            mean_speed = eng.lane.getLastStepMeanSpeed(lane)
                        except:
                            mean_speed = 0.0
                    else:
                        mean_speed = 0.0
                    
                    lane_data[lane] = {
                        'vehicle_number': vehicle_count,
                        'mean_speed': mean_speed,
                        'occupancy': waiting_count / max(vehicle_count, 1),
                        'halting_number': waiting_count
                    }
                except Exception as e:
                    # print(f"[LibSignalInterface] 获取车道 {lane} 数据失败: {e}")
                    pass
        
        # 调试输出
        if self.sim.world.run % 100 == 0:
            print(f"[update_subscription_cache] Step {self.sim.world.run}: "
                  f"收集了 {len(lane_data)} 条车道数据, 车道总车辆数={total_vehicles_in_lanes}")
        
        self._subscription_cache['lane_data'] = lane_data
        
        # 更新信号灯数据
        tl_data = {}
        step_length = self.sim.world.step_length  # 每步的时间长度（秒），LibSignal中为1秒
        
        for intersection in self.sim.world.intersections:
            try:
                # 获取当前相位索引
                current_phase_idx = intersection.current_phase
                
                # 从 SUMO 获取实际的信号灯状态字符串（如 "GGGGrrrrGGGGrrrr"）
                phase_state = eng.trafficlight.getRedYellowGreenState(intersection.id)
                
                # 计算当前相位已持续的时间（秒）
                # current_phase_time 是步数，需要乘以 step_length 转换为秒
                phase_duration_seconds = intersection.current_phase_time * step_length
                
                # 计算距离下次可能切换还有多少时间（秒）
                current_step = self.sim.world.run
                steps_until_next_decision = self._action_interval - (current_step % self._action_interval)
                
                # 最小相位时间（步数），通常是黄灯时间
                min_phase_time_steps = intersection.yellow_phase_time
                
                # 判断相位是否已满足最小持续时间
                if intersection.current_phase_time < min_phase_time_steps:
                    # 相位时间不足，下次切换至少需要等到满足最小时间
                    steps_until_can_switch = min_phase_time_steps - intersection.current_phase_time
                else:
                    # 相位时间已满足，下次决策时就可以切换
                    steps_until_can_switch = steps_until_next_decision
                
                # 转换为秒
                next_switch_seconds = steps_until_can_switch * step_length
                
                tl_data[intersection.id] = {
                    'phase_state': phase_state,           # 信号灯状态字符串（如 "GGGGrrrrGGGGrrrr"）
                    'phase_duration': float(phase_duration_seconds),  # 当前相位已持续时间（秒）
                    'phase_index': current_phase_idx,     # 相位索引
                    'next_switch': float(next_switch_seconds),  # 距离下次可能切换的时间（秒）
                }
            except Exception as e:
                if self.sim.world.run == 1:
                    print(f"[update_subscription_cache] 获取信号灯 {intersection.id} 状态失败: {e}")
        
        self._subscription_cache['traffic_light_data'] = tl_data
        
        # 调试输出（第一步）
        if self.sim.world.run == 1 and tl_data:
            sample_tl_id = next(iter(tl_data))
            sample_tl = tl_data[sample_tl_id]
            print(f"[update_subscription_cache] 示例信号灯 {sample_tl_id}: "
                  f"state={sample_tl['phase_state']}, duration={sample_tl['phase_duration']}")

