"""
模型训练控制器
负责管理模型的训练流程
"""

import os
import sys
import subprocess
import threading
import logging
import json
import time
import yaml
import shutil
from pathlib import Path
from datetime import datetime

# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# 导入适配器
sys.path.insert(0, str(PROJECT_ROOT / 'adapter'))
from adapter import ConfigConverter

logger = logging.getLogger(__name__)


class TrainingController:
    """
    模型训练控制器
    管理模型的训练过程，包括：
    - 训练任务的启动和停止
    - 训练进度监控
    - 训练参数配置
    - 训练日志记录
    """
    
    def __init__(self):
        """初始化训练控制器"""
        self.training_process = None
        self.training_thread = None
        self.is_training = False
        self.training_logs = []
        self.current_epoch = 0
        self.total_epochs = 0
        self.training_metrics = {}
        self.start_time = None
        self.current_temp_config = None  # 当前使用的临时配置文件路径
        
        logger.info("训练控制器初始化完成")
    
    def start_training(self, config):
        """
        启动训练任务
        
        Args:
            config (dict): 训练配置参数
        
        Returns:
            dict: 启动结果
        """
        if self.is_training:
            return {
                'success': False,
                'message': '已有训练任务正在运行'
            }
        
        try:
            logger.info(f"准备启动训练任务: {config}")
            
            # 构建命令行参数
            args = self._build_training_args(config)
            
            # 保存训练参数到日志目录
            self._save_training_config(config)
            
            # 启动训练线程
            self.is_training = True
            self.current_epoch = 0
            self.total_epochs = config.get('n_epochs', 2000)
            self.start_time = time.time()
            self.training_logs = []
            
            self.training_thread = threading.Thread(
                target=self._run_training,
                args=(args,),
                daemon=True
            )
            self.training_thread.start()
            
            self._add_log('info', f'训练任务已启动: {config["model_name"]}')
            
            return {
                'success': True,
                'message': '训练任务启动成功'
            }
            
        except Exception as e:
            logger.error(f"启动训练失败: {str(e)}", exc_info=True)
            self.is_training = False
            return {
                'success': False,
                'message': f'启动失败: {str(e)}'
            }
    
    def stop_training(self):
        """
        停止当前训练任务
        
        Returns:
            dict: 停止结果
        """
        if not self.is_training:
            return {
                'success': False,
                'message': '没有正在运行的训练任务'
            }
        
        try:
            logger.info("正在停止训练任务...")
            self._add_log('warning', '正在停止训练...')
            
            # 终止训练进程
            if self.training_process:
                self.training_process.terminate()
                
                # 等待最多5秒让进程优雅退出
                try:
                    self.training_process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    # 如果进程没有响应，强制kill
                    logger.warning("训练进程未响应，强制终止")
                    self.training_process.kill()
                    self.training_process.wait()
            
            self.is_training = False
            self.training_process = None
            self._add_log('info', '训练已停止')
            
            return {
                'success': True,
                'message': '训练任务已停止'
            }
            
        except Exception as e:
            logger.error(f"停止训练失败: {str(e)}", exc_info=True)
            self.is_training = False
            return {
                'success': False,
                'message': f'停止失败: {str(e)}'
            }
    
    def get_training_status(self):
        """
        获取当前训练状态
        
        Returns:
            dict: 训练状态信息
        """
        return {
            'is_training': self.is_training,
            'current_epoch': self.current_epoch,
            'total_epochs': self.total_epochs,
            'progress': (self.current_epoch / self.total_epochs * 100) if self.total_epochs > 0 else 0
        }
    
    def get_training_logs(self, limit=100):
        """
        获取训练日志
        
        Args:
            limit (int): 返回日志的最大条数
        
        Returns:
            list: 日志列表
        """
        return self.training_logs[-limit:]
    
    def _create_dynamic_config(self, config):
        """
        根据前端参数动态创建YAML配置文件
        
        Args:
            config (dict): Dashboard的训练配置
            
        Returns:
            str: 动态生成的配置文件路径
        """
        # 获取算法和场景的映射名称
        algorithm = config.get('algorithm', 'colight')
        sim_name = config.get('sim', '81')
        agent_name = ConfigConverter.ALGORITHM_MAPPING.get(algorithm, 'colight_pytorch_agent')
        network_name = ConfigConverter.SCENARIO_MAPPING.get(sim_name, '81')
        
        # 读取原始配置文件
        trainer_root = PROJECT_ROOT / 'trainer'
        original_config_path = trainer_root / 'configs' / 'agents' / 'tsc' / f'{agent_name}.yml'
        temp_config_dir = trainer_root / 'configs' / 'agents' / 'tsc'
        original_config_backup = temp_config_dir / f'{agent_name}.yml.backup'
        
        if not original_config_path.exists():
            raise FileNotFoundError(f"找不到算法配置文件: {original_config_path}")
        
        # 备份和恢复机制：
        # 1. 首次运行时，创建 .backup 文件保存原始配置
        # 2. 每次训练前，从 .backup 恢复，确保从干净状态开始
        # 3. 应用 Dashboard 的动态参数覆盖后保存
        if not original_config_backup.exists():
            # 首次运行，创建备份
            shutil.copy2(original_config_path, original_config_backup)
            logger.info(f"已创建原始配置备份: {original_config_backup}")
        else:
            # 从备份恢复原始配置
            shutil.copy2(original_config_backup, original_config_path)
            logger.info(f"已从备份恢复原始配置")
        
        # 加载配置（保留includes，让LibSignal自己处理）
        with open(original_config_path, 'r', encoding='utf-8') as f:
            agent_config = yaml.safe_load(f) or {}
        
        # 确保必要的节点存在
        if 'trainer' not in agent_config:
            agent_config['trainer'] = {}
        if 'model' not in agent_config:
            agent_config['model'] = {}
        if 'logger' not in agent_config:
            agent_config['logger'] = {}
        
        # 训练器参数（只覆盖需要动态调整的）
        agent_config['trainer']['episodes'] = config.get('n_epochs', 200)
        agent_config['trainer']['steps'] = config.get('sim_steps', 5000)
        agent_config['trainer']['test_steps'] = config.get('sim_steps', 5000)
        agent_config['trainer']['action_interval'] = config.get('action_interval', 10)
        agent_config['trainer']['test_interval'] = config.get('save_epochs', 10)
        agent_config['trainer']['thread'] = config.get('thread_num', 4)
        
        # 模型参数（只覆盖需要动态调整的）
        agent_config['model']['batch_size'] = config.get('batch', 64)
        agent_config['model']['learning_rate'] = config.get('learning_rate', 0.001)
        agent_config['model']['gamma'] = config.get('gamma', 0.95)
        agent_config['model']['train_model'] = True  # 确保训练模式
        
        # 保存设置（只覆盖需要动态调整的）
        agent_config['logger']['save_model'] = True
        agent_config['logger']['save_rate'] = config.get('save_epochs', 10)
        
        # 直接使用原始名称（因为 Registry 中只注册了这个名字）
        temp_agent_name = agent_name
        temp_config_path = original_config_path
        
        # 保存动态配置（保留includes，让LibSignal自己处理）
        with open(temp_config_path, 'w', encoding='utf-8') as f:
            yaml.dump(agent_config, f, default_flow_style=False, allow_unicode=True)
        
        logger.info(f"动态配置文件已生成: {temp_config_path}")
        logger.info(f"训练参数: episodes={agent_config['trainer']['episodes']}, "
                   f"steps={agent_config['trainer']['steps']}, "
                   f"batch={agent_config['model']['batch_size']}, "
                   f"lr={agent_config['model']['learning_rate']}")
        
        # 返回agent名称（不带.yml后缀，用于传递给--agent参数）
        return temp_agent_name
    
    def _merge_dict(self, base, override):
        """
        深度合并两个字典
        override中的值会覆盖base中的值
        """
        result = base.copy()
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._merge_dict(result[key], value)
            else:
                result[key] = value
        return result
    
    def _build_training_args(self, config):
        """
        构建训练命令行参数（LibSignal格式）
        
        Args:
            config (dict): Dashboard的训练配置
                - algorithm: 算法名称（如 'colight'）
                - sim: 场景名称（如 '81'）
                - model_name: 模型名称
                - n_epochs: episodes数
                - n_iters: steps数
                - batch: batch size
                - learning_rate: 学习率
                - gamma: 折扣因子
                - action_interval: 动作间隔
                - save_epochs: 测试/保存间隔
                - 其他参数...
        
        Returns:
            list: 命令行参数列表
        """
        # 第1步：根据前端参数动态生成配置文件
        # 返回值是临时的agent名称（不带.yml后缀）
        temp_agent_name = self._create_dynamic_config(config)
        
        # 记录当前使用的临时配置文件
        trainer_root = PROJECT_ROOT / 'trainer'
        self.current_temp_config = trainer_root / 'configs' / 'agents' / 'tsc' / f'{temp_agent_name}.yml'
        
        # LibSignal 训练入口点
        trainer_root = PROJECT_ROOT / 'trainer'
        run_script = trainer_root / 'run.py'
        
        # 场景映射（Dashboard名称 → LibSignal network名称）
        sim_name = config.get('sim', '81')
        network_name = ConfigConverter.SCENARIO_MAPPING.get(sim_name, '81')
        
        # 基本参数
        args = [
            sys.executable,  # python解释器
            str(run_script),
        ]
        
        # LibSignal 核心参数
        args.extend([
            '--task', 'tsc',  # 任务类型（固定）
            '--agent', temp_agent_name,  # 使用动态生成的agent配置
            '--world', 'sumo',  # 仿真器（固定）
            '--network', network_name,  # 网络名称
            '--dataset', 'onfly',  # 数据集类型（固定为在线生成）
        ])
        
        # 实验配置
        model_name = config.get('model_name', 'training')
        args.extend([
            '--prefix', model_name,  # 实验前缀
            '--thread_num', str(config.get('thread_num', 4)),  # 线程数
            '--interface', 'libsumo',  # SUMO接口（固定为libsumo以提高性能）
        ])
        
        # GPU配置
        gpu_id = config.get('gpu', '0')
        args.extend(['--ngpu', str(gpu_id)])
        
        # 日志输出
        logger.info(f"使用动态配置: {temp_agent_name}")
        logger.info(f"场景: {sim_name} → {network_name}")
        logger.info(f"模型名称: {model_name}")
        logger.info(f"完整命令: {' '.join(args)}")
        
        return args
    
    def _save_training_config(self, config):
        """
        保存训练配置到文件
        LibSignal 的输出目录结构：
        trainer/data/output_data/tsc/{agent}_{network}/{prefix}/
        """
        try:
            # 获取算法和场景的映射名称
            algorithm = config.get('algorithm', 'colight')
            sim_name = config.get('sim', '81')
            agent_name = ConfigConverter.ALGORITHM_MAPPING.get(algorithm, 'colight_pytorch_agent')
            network_name = ConfigConverter.SCENARIO_MAPPING.get(sim_name, '81')
            prefix = config.get('model_name', 'training')
            
            # LibSignal 输出目录
            trainer_root = PROJECT_ROOT / 'trainer'
            output_dir = trainer_root / 'data' / 'output_data' / 'tsc' / f'sumo_{agent_name}' / f'sumo{network_name}' / prefix
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # 保存 Dashboard 提供的配置
            config_file = output_dir / 'dashboard_config.json'
            with open(config_file, 'w', encoding='utf-8') as f:
                json.dump({
                    'config': config,
                    'start_time': datetime.now().isoformat(),
                    'description': config.get('description', ''),
                    'libsignal_agent': agent_name,
                    'libsignal_network': network_name
                }, f, ensure_ascii=False, indent=2)
            
            logger.info(f"训练配置已保存到: {config_file}")
            logger.info(f"LibSignal 输出目录: {output_dir}")
        except Exception as e:
            logger.error(f"保存训练配置失败: {e}")
    
    def _run_training(self, args):
        """
        在后台运行训练进程
        工作目录设置为 trainer，以匹配 LibSignal 的路径设置
        """
        try:
            cmd_str = ' '.join(args)
            self._add_log('info', f'执行命令: {cmd_str}')
            logger.info(f'[训练] 完整命令: {cmd_str}')
            
            # LibSignal 需要在 trainer 目录下运行
            trainer_dir = PROJECT_ROOT / 'trainer'
            logger.info(f'[训练] 工作目录: {trainer_dir}')
            
            # 启动训练进程
            self.training_process = subprocess.Popen(
                args,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                universal_newlines=True,
                bufsize=1,
                cwd=str(trainer_dir)  # 重要：工作目录设置为 trainer
            )
            
            # 实时读取输出
            for line in iter(self.training_process.stdout.readline, ''):
                if not line:
                    break
                
                line = line.strip()
                if line:
                    self._add_log('output', line)
                    # 每10行输出一次到logger便于调试
                    if len(self.training_logs) % 10 == 0:
                        logger.info(f'[训练输出] {line}')
                    self._parse_training_output(line)
            
            # 等待进程结束
            return_code = self.training_process.wait()
            
            if return_code == 0:
                self._add_log('success', '训练完成')
                logger.info('[训练] 训练成功完成')
            else:
                error_msg = f'训练异常结束，退出码: {return_code}'
                self._add_log('error', error_msg)
                logger.error(f'[训练] {error_msg}')
                
                # 输出最后10条日志到主logger以便调试
                recent_logs = self.training_logs[-10:]
                logger.error('[训练] 最后10条日志:')
                for log in recent_logs:
                    logger.error(f"  [{log['level']}] {log['message']}")
            
        except Exception as e:
            logger.error(f"训练过程异常: {e}", exc_info=True)
            self._add_log('error', f'训练异常: {str(e)}')
        finally:
            self.is_training = False
            self.training_process = None
    
    def _parse_training_output(self, line):
        """
        解析训练输出，提取epoch等信息
        
        LibSignal 的输出格式示例：
        - "Episode 10/200: 0%| | 0/5000 [00:00<?, ?step/s]"
        - "训练进度: 4%|▍ | 9/200 [13:43<4:41:43, 88.50s/episode, ...]"
        """
        try:
            import re
            
            # 匹配 "Episode X/Y" 格式（每个episode的步骤进度）
            match = re.search(r'Episode\s+(\d+)/\d+:', line)
            if match:
                epoch = int(match.group(1))
                if epoch != self.current_epoch:
                    self.current_epoch = epoch
                    logger.info(f'[训练] Episode进度更新: {self.current_epoch}/{self.total_epochs}')
                return
            
            # 匹配 "训练进度: X%|... | X/Y" 格式（总体进度）
            match = re.search(r'训练进度:.*?\|\s+(\d+)/\d+\s+\[', line)
            if match:
                epoch = int(match.group(1))
                if epoch != self.current_epoch:
                    self.current_epoch = epoch
                    logger.info(f'[训练] 总体进度更新: {self.current_epoch}/{self.total_epochs}')
                return
                
        except Exception as e:
            logger.debug(f"解析训练输出失败: {e}")
    
    def _add_log(self, level, message):
        """添加日志记录"""
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'level': level,
            'message': message
        }
        self.training_logs.append(log_entry)
        
        # 限制日志数量
        if len(self.training_logs) > 1000:
            self.training_logs = self.training_logs[-1000:]
        
        # 同时记录到logger
        if level == 'error':
            logger.error(message)
        elif level == 'warning':
            logger.warning(message)
        else:
            logger.info(message)
    

