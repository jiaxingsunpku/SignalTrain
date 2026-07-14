#!/usr/bin/env python3
"""
将 OD JSON 文件转换为 SUMO 路由文件 (.rou.xml)

用法:
    python convert_od_to_rou.py --od od.json --output my_network.rou.xml
    python convert_od_to_rou.py --od od.json --output my_network.rou.xml --total-vehicles 3000
    python convert_od_to_rou.py --od od.json --output my_network.rou.xml --duration 3600 --vehicles 5000
"""

import json
import argparse
import numpy as np
from xml.etree.ElementTree import Element, SubElement, ElementTree, tostring
from xml.dom import minidom


def parse_args():
    parser = argparse.ArgumentParser(description='转换 OD JSON 到 SUMO 路由文件')
    parser.add_argument('--od', type=str, required=True, help='输入的 od.json 文件路径')
    parser.add_argument('--output', type=str, required=True, help='输出的 .rou.xml 文件路径')
    parser.add_argument('--total-vehicles', type=int, default=3000, 
                        help='总车辆数 (默认: 3000)')
    parser.add_argument('--duration', type=int, default=3600, 
                        help='仿真时长(秒) (默认: 3600)')
    parser.add_argument('--vtype-id', type=str, default='car', 
                        help='车辆类型ID (默认: car)')
    parser.add_argument('--max-speed', type=float, default=15.0, 
                        help='最大速度 m/s (默认: 15.0)')
    parser.add_argument('--accel', type=float, default=2.6, 
                        help='加速度 m/s² (默认: 2.6)')
    parser.add_argument('--decel', type=float, default=4.5, 
                        help='减速度 m/s² (默认: 4.5)')
    parser.add_argument('--length', type=float, default=5.0, 
                        help='车辆长度 m (默认: 5.0)')
    parser.add_argument('--distribution', type=str, default='uniform',
                        choices=['uniform', 'poisson'],
                        help='发车时间分布 (默认: uniform)')
    return parser.parse_args()


def load_od_json(od_file):
    """加载 OD JSON 文件"""
    print(f"正在加载 OD 文件: {od_file}")
    with open(od_file, 'r') as f:
        od_data = json.load(f)
    print(f"  - 起始边数量: {len(od_data)}")
    
    # 统计总路径数和总权重
    total_routes = 0
    total_weight = 0
    for origin, destinations in od_data.items():
        total_routes += len(destinations)
        total_weight += sum(d['weight'] for d in destinations)
    
    print(f"  - 总路径数: {total_routes}")
    print(f"  - 总权重: {total_weight:.2f}")
    return od_data


def generate_vehicles(od_data, total_vehicles, duration, distribution='uniform'):
    """
    根据 OD 数据和权重生成车辆列表
    
    返回: [(depart_time, route_edges), ...]
    """
    print(f"\n生成 {total_vehicles} 辆车辆...")
    
    # 收集所有路径及其权重
    all_routes = []
    all_weights = []
    
    for origin, destinations in od_data.items():
        for dest_info in destinations:
            route = dest_info['route']
            weight = dest_info['weight']
            if weight > 0 and len(route) > 0:  # 只考虑有效路径
                all_routes.append(route)
                all_weights.append(weight)
    
    if not all_routes:
        raise ValueError("没有找到有效路径！")
    
    print(f"  - 有效路径数: {len(all_routes)}")
    
    # 归一化权重
    total_weight = sum(all_weights)
    if total_weight == 0:
        # 如果权重都是 0，使用均匀分布
        print("  ⚠️  所有权重为 0，使用均匀分布")
        probabilities = [1.0 / len(all_weights)] * len(all_weights)
    else:
        probabilities = [w / total_weight for w in all_weights]
    
    # 根据权重分配车辆到各个路径
    vehicles = []
    
    # 方法1: 使用多项分布精确分配
    route_indices = np.random.choice(
        len(all_routes), 
        size=total_vehicles, 
        p=probabilities
    )
    
    # 生成发车时间
    if distribution == 'uniform':
        # 均匀分布
        depart_times = np.linspace(0, duration - 1, total_vehicles, dtype=int)
        np.random.shuffle(depart_times)
    elif distribution == 'poisson':
        # 泊松过程
        intervals = np.random.exponential(duration / total_vehicles, total_vehicles)
        depart_times = np.cumsum(intervals).astype(int)
        depart_times = depart_times[depart_times < duration]
        total_vehicles = len(depart_times)
    else:
        depart_times = np.linspace(0, duration - 1, total_vehicles, dtype=int)
    
    # 组合车辆信息
    for i, route_idx in enumerate(route_indices):
        if i < len(depart_times):
            depart_time = int(depart_times[i])
            route = all_routes[route_idx]
            vehicles.append((depart_time, route))
    
    # 按发车时间排序
    vehicles.sort(key=lambda x: x[0])
    
    print(f"  ✓ 成功生成 {len(vehicles)} 辆车辆")
    return vehicles


def create_rou_xml(vehicles, args):
    """创建 SUMO 路由 XML"""
    print(f"\n创建 SUMO 路由文件...")
    
    # 创建根元素
    root = Element('routes')
    root.set('xmlns:xsi', 'http://www.w3.org/2001/XMLSchema-instance')
    root.set('xsi:noNamespaceSchemaLocation', 'http://sumo.dlr.de/xsd/routes_file.xsd')
    
    # 添加车辆类型
    vtype = SubElement(root, 'vType')
    vtype.set('id', args.vtype_id)
    vtype.set('accel', str(args.accel))
    vtype.set('decel', str(args.decel))
    vtype.set('length', str(args.length))
    vtype.set('maxSpeed', str(args.max_speed))
    vtype.set('minGap', '2.5')
    vtype.set('width', '2.0')
    
    # 添加车辆
    for i, (depart_time, route_edges) in enumerate(vehicles):
        vehicle = SubElement(root, 'vehicle')
        vehicle.set('depart', str(depart_time))
        vehicle.set('id', str(i))
        vehicle.set('type', args.vtype_id)
        
        route = SubElement(vehicle, 'route')
        route.set('edges', ' '.join(route_edges))
    
    return root


def prettify_xml(elem):
    """美化 XML 输出"""
    rough_string = tostring(elem, encoding='utf-8')
    reparsed = minidom.parseString(rough_string)
    return reparsed.toprettyxml(indent='\t', encoding='utf-8')


def main():
    args = parse_args()
    
    print("=" * 60)
    print("OD JSON 到 SUMO 路由文件转换工具")
    print("=" * 60)
    
    # 加载 OD 数据
    od_data = load_od_json(args.od)
    
    # 生成车辆
    vehicles = generate_vehicles(od_data, args.total_vehicles, args.duration, args.distribution)
    
    # 创建 XML
    root = create_rou_xml(vehicles, args)
    
    # 保存文件
    print(f"\n保存路由文件到: {args.output}")
    with open(args.output, 'wb') as f:
        f.write(prettify_xml(root))
    
    # 统计信息
    print("\n" + "=" * 60)
    print("转换完成！")
    print("=" * 60)
    print(f"总车辆数: {len(vehicles)}")
    print(f"仿真时长: {args.duration} 秒")
    if len(vehicles) > 0:
        print(f"首辆车发车时间: {vehicles[0][0]} 秒")
        print(f"末辆车发车时间: {vehicles[-1][0]} 秒")
        avg_interval = args.duration / len(vehicles) if len(vehicles) > 0 else 0
        print(f"平均发车间隔: {avg_interval:.2f} 秒")
    print(f"输出文件: {args.output}")
    print("=" * 60)


if __name__ == '__main__':
    main()
