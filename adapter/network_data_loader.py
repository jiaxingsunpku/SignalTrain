"""
网络数据加载器（适配器组件）

负责从 trainer 的 SUMO 网络文件加载数据并转换为 Dashboard 格式。
这是适配层的一部分，连接 trainer 和 dashboard 两个独立系统。

参考自 sumo-ppo-gnn/sumo/networkdata.py
"""

import sys
import os
import pickle
from pathlib import Path

# SUMO 工具导入
if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
    import sumolib
else:
    sys.exit("请设置环境变量 'SUMO_HOME'")


class NetworkDataLoader:
    """
    网络数据加载器
    
    从 SUMO .net.xml 文件加载网络数据，转换为 Dashboard 所需格式。
    """
    
    def __init__(self, net_file_path):
        """
        初始化网络数据加载器
        
        Args:
            net_file_path: SUMO 网络文件路径 (.net.xml)
        """
        print(f"[NetworkDataLoader] 加载网络文件: {net_file_path}")
        self.net = sumolib.net.readNet(net_file_path)
        self.edge_data = self._get_edge_data()
        self.lane_data = self._get_lane_data()
        self.node_data, self.intersection_data = self._get_node_data()
        print("[NetworkDataLoader] 网络数据加载完成")
    
    def get_network_data(self):
        """
        获取完整的网络数据（Dashboard 格式）
        
        Returns:
            dict: {
                'lane': {...},        # 车道数据
                'edge': {...},        # 道路数据
                'node': {...},        # 节点数据
                'inter': {...},       # 路口数据（有信号灯的节点）
                'origin': [...],      # 起点道路
                'destination': [...]  # 终点道路
            }
        """
        return {
            'lane': self.lane_data,
            'edge': self.edge_data,
            'origin': self._find_origin_edges(),
            'destination': self._find_destination_edges(),
            'node': self.node_data,
            'inter': self.intersection_data
        }
    
    def _find_destination_edges(self):
        """查找终点道路（没有后续道路的道路）"""
        next_edges = {e: 0 for e in self.edge_data}
        for e in self.edge_data:
            for next_e in self.edge_data[e]['incoming']:
                next_edges[next_e] += 1
        
        destinations = [e for e in next_edges if next_edges[e] == 0]
        return destinations
    
    def _find_origin_edges(self):
        """查找起点道路（没有前序道路的道路）"""
        next_edges = {e: 0 for e in self.edge_data}
        for e in self.edge_data:
            for next_e in self.edge_data[e]['outgoing']:
                next_edges[next_e] += 1
        
        origins = [e for e in next_edges if next_edges[e] == 0]
        return origins
    
    def _get_edge_data(self):
        """解析道路数据"""
        edges = self.net.getEdges()
        edge_data = {str(edge.getID()): {} for edge in edges}
        
        for edge in edges:
            edge_ID = str(edge.getID())
            edge_data[edge_ID]['lanes'] = [str(lane.getID()) for lane in edge.getLanes()]
            edge_data[edge_ID]['length'] = float(edge.getLength())
            edge_data[edge_ID]['outgoing'] = [str(out.getID()) for out in edge.getOutgoing()]
            edge_data[edge_ID]['noutgoing'] = len(edge_data[edge_ID]['outgoing'])
            edge_data[edge_ID]['nlanes'] = len(edge_data[edge_ID]['lanes'])
            edge_data[edge_ID]['incoming'] = [str(inc.getID()) for inc in edge.getIncoming()]
            edge_data[edge_ID]['outnode'] = str(edge.getFromNode().getID())
            edge_data[edge_ID]['incnode'] = str(edge.getToNode().getID())
            edge_data[edge_ID]['speed'] = float(edge.getSpeed())
            edge_data[edge_ID]['outnode_coord'] = edge.getToNode().getCoord()
            edge_data[edge_ID]['incnode_coord'] = edge.getFromNode().getCoord()
        
        return edge_data
    
    def _get_lane_data(self):
        """解析车道数据"""
        # 收集所有车道ID
        lane_ids = []
        for edge in self.edge_data:
            lane_ids.extend(self.edge_data[edge]['lanes'])
        
        # 创建车道对象
        lanes = [self.net.getLane(lane) for lane in lane_ids]
        lane_data = {lane: {} for lane in lane_ids}
        
        for lane in lanes:
            lane_id = lane.getID()
            lane_data[lane_id]['length'] = lane.getLength()
            lane_data[lane_id]['speed'] = lane.getSpeed()
            lane_data[lane_id]['edge'] = str(lane.getEdge().getID())
            lane_data[lane_id]['outgoing'] = {}
            
            # 解析出口连接
            moveid = []
            for conn in lane.getOutgoing():
                out_id = str(conn.getToLane().getID())
                lane_data[lane_id]['outgoing'][out_id] = {
                    'dir': str(conn.getDirection()),
                    'index': conn.getTLLinkIndex()
                }
                moveid.append(str(conn.getDirection()))
            
            lane_data[lane_id]['movement'] = ''.join(sorted(moveid))
            lane_data[lane_id]['incoming'] = []
        
        # 确定进入车道
        for lane in lane_data:
            for inc in lane_data:
                if lane == inc:
                    continue
                if inc in lane_data[lane]['outgoing']:
                    lane_data[inc]['incoming'].append(lane)
        
        return lane_data
    
    def _get_node_data(self):
        """解析节点和路口数据"""
        nodes = self.net.getNodes()
        node_data = {node.getID(): {} for node in nodes}
        
        for node in nodes:
            node_id = node.getID()
            
            # 进出道路（转换为 list 以便序列化）
            node_data[node_id]['incoming'] = [str(edge.getID()) for edge in node.getIncoming()]
            node_data[node_id]['outgoing'] = [str(edge.getID()) for edge in node.getOutgoing()]
            
            # 交通信号灯索引
            node_data[node_id]['tlsindex'] = {
                conn.getTLLinkIndex(): str(conn.getFromLane().getID())
                for conn in node.getConnections()
            }
            node_data[node_id]['tlsindexdir'] = {
                conn.getTLLinkIndex(): str(conn.getDirection())
                for conn in node.getConnections()
            }
            
            # 邻居节点（只考虑有信号灯的）
            neighbours = set()
            for edge_ID in node_data[node_id]['incoming']:
                outnode = self.edge_data[edge_ID]['outnode']
                if "traffic_light" in self.net.getNode(outnode).getType():
                    neighbours.add(outnode)
            
            for edge_ID in node_data[node_id]['outgoing']:
                incnode = self.edge_data[edge_ID]['incnode']
                if "traffic_light" in self.net.getNode(incnode).getType():
                    neighbours.add(incnode)
            
            # 转换为 list
            node_data[node_id]['neighbours'] = list(neighbours)
            
            # 坐标
            pos = node.getCoord()
            node_data[node_id]['x'] = pos[0]
            node_data[node_id]['y'] = pos[1]
        
        # 筛选出有信号灯的路口
        intersection_data = {
            str(node): node_data[node]
            for node in node_data
            if "traffic_light" in self.net.getNode(node).getType()
        }
        
        # 为每个路口添加 incoming_lanes 和 have_tl 字段（Dashboard 需要）
        for inter_id in intersection_data:
            intersection_data[inter_id]['have_tl'] = True
            
            # 收集所有进入该路口的车道
            incoming_lanes = []
            for edge_id in intersection_data[inter_id]['incoming']:
                if edge_id in self.edge_data:
                    incoming_lanes.extend(self.edge_data[edge_id]['lanes'])
            intersection_data[inter_id]['incoming_lanes'] = incoming_lanes
            
            # 收集所有离开该路口的车道
            outgoing_lanes = []
            for edge_id in intersection_data[inter_id]['outgoing']:
                if edge_id in self.edge_data:
                    outgoing_lanes.extend(self.edge_data[edge_id]['lanes'])
            intersection_data[inter_id]['outgoing_lanes'] = outgoing_lanes
        
        return node_data, intersection_data


def load_network_from_trainer(network_name='81', trainer_root=None):
    """
    从 trainer 系统加载网络数据
    
    Args:
        network_name: 网络名称（如 '81'）
        trainer_root: trainer 根目录路径（如果不指定，自动查找）
        
    Returns:
        dict: Dashboard 格式的网络数据
    """
    if trainer_root is None:
        # 自动查找 trainer 目录
        adapter_dir = Path(__file__).parent
        trainer_root = adapter_dir.parent / 'trainer'
    else:
        trainer_root = Path(trainer_root)
    
    # 查找 .net.xml 文件
    net_file = trainer_root / 'data' / 'raw_data' / network_name / f'{network_name}.net.xml'
    
    if not net_file.exists():
        raise FileNotFoundError(f"网络文件不存在: {net_file}")
    
    # 加载网络数据
    loader = NetworkDataLoader(str(net_file))
    network_data = loader.get_network_data()
    
    print(f"[load_network_from_trainer] 加载完成:")
    print(f"  - 路口数量: {len(network_data['inter'])}")
    print(f"  - 车道数量: {len(network_data['lane'])}")
    print(f"  - 道路数量: {len(network_data['edge'])}")
    
    return network_data


def save_network_data_cache(network_data, cache_path):
    """
    保存网络数据到缓存文件
    
    Args:
        network_data: 网络数据字典
        cache_path: 缓存文件路径
    """
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(cache_path, 'wb') as f:
        pickle.dump(network_data, f)
    
    print(f"[save_network_data_cache] 缓存已保存: {cache_path}")


def load_network_data_cache(cache_path):
    """
    从缓存文件加载网络数据
    
    Args:
        cache_path: 缓存文件路径
        
    Returns:
        dict: 网络数据
    """
    with open(cache_path, 'rb') as f:
        return pickle.load(f)


if __name__ == '__main__':
    """测试网络数据加载"""
    import sys
    
    # 测试加载 81 网络
    try:
        print("=" * 60)
        print("测试网络数据加载器")
        print("=" * 60)
        
        network_data = load_network_from_trainer('81')
        
        # 显示部分数据
        print("\n路口示例（前3个）:")
        for i, (inter_id, inter_data) in enumerate(list(network_data['inter'].items())[:3]):
            print(f"\n路口 {inter_id}:")
            print(f"  坐标: ({inter_data['x']:.2f}, {inter_data['y']:.2f})")
            print(f"  进入车道数: {len(inter_data.get('incoming_lanes', []))}")
            print(f"  离开车道数: {len(inter_data.get('outgoing_lanes', []))}")
        
        print("\n=" * 60)
        print("测试完成！")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

