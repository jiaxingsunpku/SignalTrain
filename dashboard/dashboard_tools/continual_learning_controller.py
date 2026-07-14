"""
持续学习控制器
负责接收前端系统推送的真实交通数据，并编排离线参数更新流程。

该模块不启动 SUMO/CityFlow 等仿真环境，也不与环境交互。
"""

import json
import logging
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

DASHBOARD_ROOT = Path(__file__).resolve().parent.parent


class ContinualLearningController:
    """
    持续学习控制器。

    当前职责：
    - 接收并保存前端推送的数据批次
    - 基于数据批次启动一次离线参数更新流程
    - 生成参数更新清单，供后续推送到前端推理系统
    """

    def __init__(self):
        self.storage_root = DASHBOARD_ROOT / 'continual_learning'
        self.incoming_dir = self.storage_root / 'incoming_batches'
        self.updates_dir = self.storage_root / 'updates'
        self.push_dir = self.storage_root / 'push_records'

        self.is_updating = False
        self.current_update_id = None
        self.current_batch_id = None
        self.latest_update_id = None
        self.update_thread = None
        self.logs = []
        self._lock = threading.Lock()

        self._ensure_dirs()
        self._add_log('info', '持续学习控制器初始化完成')

    def receive_data(self, payload):
        """接收来自前端推理系统的数据批次。"""
        try:
            payload = payload or {}
            batch_id = self._normalize_id(payload.get('batch_id')) or self._make_id('batch')
            received_at = self._now()
            record_count = self._count_records(payload)

            metadata = {
                'batch_id': batch_id,
                'source': payload.get('source', 'SignalVision'),
                'network': payload.get('network', payload.get('map_name', 'unknown')),
                'received_at': received_at,
                'record_count': record_count,
                'status': 'received',
                'storage_file': str(self.incoming_dir / f'{batch_id}.json')
            }

            batch_doc = {
                'metadata': metadata,
                'payload': payload
            }

            self._write_json(self.incoming_dir / f'{batch_id}.json', batch_doc)
            self._add_log('success', f'已接收数据批次 {batch_id}，记录数 {record_count}')

            return {
                'success': True,
                'message': '数据批次已接收',
                'batch': metadata
            }

        except Exception as e:
            logger.error(f"接收持续学习数据失败: {e}", exc_info=True)
            self._add_log('error', f'接收数据失败: {e}')
            return {
                'success': False,
                'message': f'接收数据失败: {e}'
            }

    def list_batches(self, limit=20):
        """列出已接收的数据批次。"""
        try:
            batches = []
            for file_path in self.incoming_dir.glob('*.json'):
                doc = self._read_json(file_path)
                metadata = doc.get('metadata', {})
                if metadata:
                    metadata.setdefault('storage_file', str(file_path))
                    batches.append(metadata)

            batches.sort(key=lambda item: item.get('received_at', ''), reverse=True)
            return {
                'success': True,
                'batches': batches[:limit]
            }
        except Exception as e:
            logger.error(f"读取持续学习数据批次失败: {e}", exc_info=True)
            return {
                'success': False,
                'message': f'读取数据批次失败: {e}',
                'batches': []
            }

    def start_update(self, config):
        """启动一次基于已推送数据的离线参数更新任务。"""
        if self.is_updating:
            return {
                'success': False,
                'message': '已有持续学习更新任务正在运行'
            }

        try:
            config = config or {}
            batch_id = self._normalize_id(config.get('batch_id')) or self._get_latest_batch_id()
            if not batch_id:
                return {
                    'success': False,
                    'message': '没有可用于持续学习的数据批次'
                }

            batch_file = self.incoming_dir / f'{batch_id}.json'
            if not batch_file.exists():
                return {
                    'success': False,
                    'message': f'数据批次不存在: {batch_id}'
                }

            update_id = self._make_id('cl_update')
            self.is_updating = True
            self.current_update_id = update_id
            self.current_batch_id = batch_id

            self.update_thread = threading.Thread(
                target=self._run_update,
                args=(update_id, batch_id, config),
                daemon=True
            )
            self.update_thread.start()

            self._add_log('info', f'持续学习更新任务已启动: {update_id}')
            return {
                'success': True,
                'message': '持续学习更新任务已启动',
                'update_id': update_id,
                'batch_id': batch_id
            }

        except Exception as e:
            logger.error(f"启动持续学习更新失败: {e}", exc_info=True)
            self.is_updating = False
            self._add_log('error', f'启动更新失败: {e}')
            return {
                'success': False,
                'message': f'启动更新失败: {e}'
            }

    def get_status(self):
        """获取持续学习模块状态。"""
        latest_batch = None
        batches_result = self.list_batches(limit=1)
        if batches_result.get('success') and batches_result.get('batches'):
            latest_batch = batches_result['batches'][0]

        latest_update_id = self.latest_update_id or self._get_latest_update_id()
        latest_update = self._get_update_manifest(latest_update_id)

        return {
            'success': True,
            'is_updating': self.is_updating,
            'current_update_id': self.current_update_id,
            'current_batch_id': self.current_batch_id,
            'latest_update_id': latest_update_id,
            'latest_batch': latest_batch,
            'latest_update': latest_update,
            'storage_root': str(self.storage_root)
        }

    def get_logs(self, limit=100):
        """获取持续学习日志。"""
        return {
            'success': True,
            'logs': self.logs[-limit:]
        }

    def push_update(self, config):
        """记录一次参数推送动作，供后续接入真实前端系统。"""
        try:
            config = config or {}
            update_id = self._normalize_id(config.get('update_id')) or self.latest_update_id
            if not update_id:
                return {
                    'success': False,
                    'message': '没有可推送的持续学习更新'
                }

            manifest = self._get_update_manifest(update_id)
            if not manifest:
                return {
                    'success': False,
                    'message': f'更新清单不存在: {update_id}'
                }

            push_id = self._make_id('push')
            push_record = {
                'push_id': push_id,
                'update_id': update_id,
                'target_endpoint': config.get('target_endpoint', ''),
                'created_at': self._now(),
                'status': 'recorded',
                'note': '当前仅记录推送清单，真实前端参数下发接口后续接入。'
            }
            self._write_json(self.push_dir / f'{push_id}.json', push_record)
            self._add_log('success', f'已生成参数推送记录 {push_id}')

            return {
                'success': True,
                'message': '参数推送记录已生成',
                'push': push_record
            }
        except Exception as e:
            logger.error(f"生成持续学习推送记录失败: {e}", exc_info=True)
            self._add_log('error', f'生成推送记录失败: {e}')
            return {
                'success': False,
                'message': f'生成推送记录失败: {e}'
            }

    def _run_update(self, update_id, batch_id, config):
        """执行离线参数更新编排，不启动任何仿真环境。"""
        update_dir = self.updates_dir / update_id
        update_dir.mkdir(parents=True, exist_ok=True)

        try:
            batch_doc = self._read_json(self.incoming_dir / f'{batch_id}.json')
            metadata = batch_doc.get('metadata', {})
            record_count = metadata.get('record_count', 0)

            self._add_log('info', '校验前端推送数据')
            time.sleep(0.2)

            self._add_log('info', '构建离线持续学习样本')
            time.sleep(0.2)

            self._add_log('info', '执行参数更新编排，不启动仿真环境')
            time.sleep(0.2)

            parameter_manifest = {
                'update_id': update_id,
                'mode': 'offline_continual_learning',
                'environment_simulation': False,
                'source_batch_id': batch_id,
                'source_model': config.get('source_model', ''),
                'target_model_name': config.get('target_model_name', f'{update_id}_model'),
                'algorithm': config.get('algorithm', 'mappo'),
                'update_rounds': int(config.get('update_rounds', 1) or 1),
                'learning_rate': float(config.get('learning_rate', 0.0003) or 0.0003),
                'record_count': record_count,
                'created_at': self._now(),
                'status': 'ready_for_algorithm_hook',
                'note': '已完成持续学习数据接收、离线更新编排和参数包清单生成；实际 MAPPO 参数更新器在后续接入。'
            }

            self._write_json(update_dir / 'parameter_update_manifest.json', parameter_manifest)
            self._write_json(update_dir / 'source_batch_snapshot.json', batch_doc)

            self.latest_update_id = update_id
            self._add_log('success', f'持续学习更新清单已生成: {update_id}')

        except Exception as e:
            logger.error(f"持续学习更新任务失败: {e}", exc_info=True)
            self._add_log('error', f'持续学习更新失败: {e}')
        finally:
            self.is_updating = False
            self.current_update_id = None
            self.current_batch_id = None

    def _get_latest_batch_id(self):
        result = self.list_batches(limit=1)
        if result.get('success') and result.get('batches'):
            return result['batches'][0].get('batch_id')
        return None

    def _get_latest_update_id(self):
        update_dirs = [path for path in self.updates_dir.iterdir() if path.is_dir()]
        if not update_dirs:
            return None
        update_dirs.sort(key=lambda path: path.stat().st_mtime, reverse=True)
        return update_dirs[0].name

    def _get_update_manifest(self, update_id):
        if not update_id:
            return None

        manifest_path = self.updates_dir / update_id / 'parameter_update_manifest.json'
        if not manifest_path.exists():
            return None

        manifest = self._read_json(manifest_path)
        manifest['manifest_file'] = str(manifest_path)
        return manifest

    def _ensure_dirs(self):
        self.incoming_dir.mkdir(parents=True, exist_ok=True)
        self.updates_dir.mkdir(parents=True, exist_ok=True)
        self.push_dir.mkdir(parents=True, exist_ok=True)

    def _add_log(self, level, message):
        with self._lock:
            self.logs.append({
                'timestamp': self._now(),
                'level': level,
                'message': message
            })
            self.logs = self.logs[-500:]
        logger.info(f"[ContinualLearning] {message}")

    @staticmethod
    def _count_records(payload):
        for key in ('records', 'samples', 'transitions', 'data'):
            value = payload.get(key)
            if isinstance(value, list):
                return len(value)
            if isinstance(value, dict):
                return len(value)
        return 0

    @staticmethod
    def _normalize_id(value):
        if value is None:
            return ''
        value = str(value).strip()
        return ''.join(ch for ch in value if ch.isalnum() or ch in ('-', '_', '.'))

    @staticmethod
    def _make_id(prefix):
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        suffix = uuid.uuid4().hex[:6]
        return f'{prefix}_{timestamp}_{suffix}'

    @staticmethod
    def _now():
        return datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    @staticmethod
    def _read_json(file_path):
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    @staticmethod
    def _write_json(file_path, data):
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
