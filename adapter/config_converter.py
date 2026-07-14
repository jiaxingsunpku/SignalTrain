"""
配置转换工具

将 Dashboard 的参数格式转换为 LibSignal 训练系统的参数格式
"""

import os
import sys
from pathlib import Path
from typing import Dict, Any, List

# 尝试相对导入，如果失败则使用绝对导入
try:
    from .standard_interface import StandardArgs
except ImportError:
    from standard_interface import StandardArgs


class ConfigConverter:
    """
    配置转换器
    
    职责：
    1. 将 StandardArgs 转换为 LibSignal run.py 期望的参数对象
    2. 映射算法名称（maxpressure → maxpressure_agent）
    3. 映射场景名称（81 → sumo81）
    4. 生成 LibSignal 所需的其他参数
    """
    
    # 算法名称映射：Dashboard名称 → LibSignal Agent名称
    ALGORITHM_MAPPING = {
        'colight': 'colight_pytorch_agent',
        'ppo': 'ppo_pfrl',
        'ppo_pfrl': 'ppo_pfrl',
        'maxpressure': 'maxpressure',
        'fixedtime': 'fixedtime',
    }
    
    # 场景名称映射：Dashboard名称 → LibSignal网络名称（实际的目录/文件名）
    SCENARIO_MAPPING = {
        '81': '81',
        'sumo81': '81',
        'ezhou': 'ezhou',
        'hangzhou': 'hangzhou',
        'sumohz4x4': 'hangzhou',
        'manhattan': 'manhattan',
    }

    DEFAULT_PREFIX = {
        ('colight', '81'): 'test',
        ('colight', 'manhattan'): 'test',
        ('ppo', 'ezhou'): 'ppo_pfrl_ezhou',
        ('ppo_pfrl', 'ezhou'): 'ppo_pfrl_ezhou',
    }

    DEFAULT_LOAD_EPISODE = {
        ('colight', '81'): 40,
        ('colight', 'manhattan'): 160,
        ('ppo', 'ezhou'): 100,
        ('ppo_pfrl', 'ezhou'): 100,
    }

    @classmethod
    def _normalize_algorithm(cls, algorithm: str) -> str:
        return algorithm.replace('_gui', '').replace('_db', '')

    @classmethod
    def _get_default_prefix(cls, algorithm: str, scenario: str) -> str:
        return cls.DEFAULT_PREFIX.get((algorithm, scenario), 'test')

    @classmethod
    def _get_default_load_episode(cls, algorithm: str, scenario: str):
        return cls.DEFAULT_LOAD_EPISODE.get((algorithm, scenario))
    
    @classmethod
    def standard_to_libsignal(cls, std_args: StandardArgs) -> Any:
        """
        将 StandardArgs 转换为 LibSignal 参数对象
        
        Args:
            std_args: 标准化参数对象
            
        Returns:
            LibSignal 参数对象（模拟 argparse.Namespace）
        """
        # 创建一个类似 argparse.Namespace 的对象
        class LibSignalArgs:
            pass
        
        args = LibSignalArgs()
        
        # ========== 基本参数 ==========
        args.task = 'tsc'  # LibSignal 任务类型固定为 tsc
        
        normalized_algorithm = cls._normalize_algorithm(std_args.tsc)

        # 算法映射（默认使用 CoLight）
        args.agent = cls.ALGORITHM_MAPPING.get(normalized_algorithm, 'colight_pytorch_agent')
        
        # 场景映射
        args.network = cls.SCENARIO_MAPPING.get(std_args.sim, '81')
        
        # 运行模式
        args.world = 'sumo'  # LibSignal 仿真器类型固定为 sumo
        args.dataset = 'onfly'  # 数据集类型
        
        # ========== 仿真参数 ==========
        # LibSignal 使用 libsumo/traci 接口
        args.interface = 'libsumo' if std_args.nogui else 'traci'
        args.gui = not std_args.nogui  # LibSignal 使用 gui 而不是 nogui
        args.gui_delay = std_args.step_delay if not std_args.nogui else 0.1
        
        # 延迟类型
        args.delay_type = 'apx'
        
        # ========== 线程和GPU参数 ==========
        args.thread_num = 4
        args.ngpu = "0"
        args.seed = None
        args.debug = False
        
        # ========== 实验参数 ==========
        args.prefix = cls._get_default_prefix(normalized_algorithm, std_args.sim)
        
        # ========== 模型加载参数 ==========
        # Dashboard 推理模式：加载已训练的模型
        args.load_model = True
        args.test_model = True
        args.train_model = False
        
        # 对于 colight 等 RL 算法，加载最新的模型
        # 模型会从 data/output_data/tsc/sumo_{agent}/{network}/{prefix}/model/ 加载
        # episodes 参数指定加载哪个epoch的模型
        load_episode = cls._get_default_load_episode(normalized_algorithm, std_args.sim)
        if load_episode is not None:
            args.load_episode = load_episode
        
        return args
    
    @classmethod
    def dashboard_config_to_standard(cls, config: Dict[str, Any]) -> StandardArgs:
        """
        将 Dashboard 的配置字典转换为 StandardArgs
        
        Args:
            config: Dashboard 配置字典
                {
                    'config': 'maxpressure',
                    'sim_name': '81',
                    'simlen': 3600,
                    'scale': 2,
                    ...
                }
            
        Returns:
            StandardArgs 对象
        """
        std_args = StandardArgs()
        
        # 基本参数
        std_args.tsc = cls._normalize_algorithm(config.get('config', 'colight'))
        std_args.sim = config.get('sim_name', '81')
        std_args.mode = 'test'  # Dashboard 只进行推理，不训练
        
        # GUI参数
        std_args.nogui = config.get('nogui', True)
        std_args.enable_db = config.get('enable_db', False)
        
        # 仿真时间参数
        std_args.simlen = config.get('simlen', 3600)
        std_args.gmin = config.get('gmin', 1)
        std_args.r = config.get('r', 3)
        std_args.y = config.get('y', 2)
        
        # 流量参数
        std_args.demand = config.get('demand', 'fixed')
        std_args.scale = config.get('scale', 2.0)
        
        # 可视化参数
        std_args.render_interval = config.get('render_interval', 400)
        std_args.step_delay = config.get('step_delay', 0.0)
        
        # 其他参数
        std_args.port = config.get('port', 8020)
        std_args.normalized_k = config.get('normalized_k', 0.5)
        std_args.offset = config.get('offset', 0.05)
        
        # 接口类型
        std_args.interface = 'traci' if not std_args.nogui else 'libsumo'
        
        return std_args
    
    @classmethod
    def get_algorithm_display_name(cls, libsignal_agent: str) -> str:
        """
        获取算法的显示名称（LibSignal Agent名称 → Dashboard显示名称）
        
        Args:
            libsignal_agent: LibSignal Agent名称
            
        Returns:
            Dashboard 显示名称
        """
        reverse_mapping = {v: k for k, v in cls.ALGORITHM_MAPPING.items()}
        return reverse_mapping.get(libsignal_agent, libsignal_agent)
    
    @classmethod
    def validate_scenario(cls, scenario: str) -> bool:
        """
        验证场景名称是否支持
        
        Args:
            scenario: 场景名称
            
        Returns:
            是否支持
        """
        return scenario in cls.SCENARIO_MAPPING
    
    @classmethod
    def validate_algorithm(cls, algorithm: str) -> bool:
        """
        验证算法名称是否支持
        
        Args:
            algorithm: 算法名称
            
        Returns:
            是否支持
        """
        return algorithm in cls.ALGORITHM_MAPPING
    
    @classmethod
    def get_supported_scenarios(cls) -> List[str]:
        """获取支持的场景列表"""
        return list(cls.SCENARIO_MAPPING.keys())
    
    @classmethod
    def get_supported_algorithms(cls) -> List[str]:
        """获取支持的算法列表"""
        return list(cls.ALGORITHM_MAPPING.keys())

