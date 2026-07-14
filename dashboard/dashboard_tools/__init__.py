"""
Dashboard工具模块
包含模型训练、交通数据、模型管理、对比实验、持续学习等工具
"""

# 工具模块延迟导入，避免循环依赖
__all__ = [
    'TrainingController',
    'DataController',
    'ModelsController',
    'ComparisonController',
    'ContinualLearningController'
]

def get_training_controller():
    """获取训练控制器"""
    from .training_controller import TrainingController
    return TrainingController

def get_data_controller():
    """获取数据控制器"""
    from .data_controller import DataController
    return DataController

def get_models_controller():
    """获取模型管理控制器"""
    from .models_controller import ModelsController
    return ModelsController

def get_comparison_controller():
    """获取对比实验控制器"""
    from .comparison_controller import ComparisonController
    return ComparisonController

def get_continual_learning_controller():
    """获取持续学习控制器"""
    from .continual_learning_controller import ContinualLearningController
    return ContinualLearningController
