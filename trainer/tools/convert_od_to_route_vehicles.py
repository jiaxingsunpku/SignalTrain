#!/usr/bin/env python3
"""
将JSON格式的OD文件转换为SUMO的.rou.xml车流文件（使用vehicle而非flow）
"""

import json
import argparse
import random


def convert_od_to_route_vehicles(json_file, output_file, 
                                 vehicles_per_weight=1,
                                 depart_interval=None,
                                 vehicle_type="DEFAULT_VEHTYPE",
                                 scale_factor=0.5,
                                 sim_duration=3600,
                                 time_slots=60,
                                 vehicles_per_slot=1):
    """
    将OD JSON文件转换为SUMO route XML文件（使用单个vehicle定义）
    
    参数:
        json_file: 输入的JSON文件路径
        output_file: 输出的.rou.xml文件路径
        vehicles_per_weight: 每个权重单位对应的车辆数（用于将权重转换为车辆数）
        depart_interval: 车辆出发间隔（秒）。如果为None，会根据sim_duration自动计算
        vehicle_type: 车辆类型ID
        scale_factor: 整体车流缩放因子（0.0-1.0），用于进一步减少车流量
        sim_duration: 目标仿真时长（秒），默认3600秒（1小时）
        time_slots: 时间切片数，将仿真时长分成多少段，每段内各OD对均匀生成车辆
                    值越大车流越密集，建议30-120
        vehicles_per_slot: 每个OD对在每个时间槽内生成的车辆数
                          建议值：0.5-2.0，默认1表示每个OD对每个槽生成1辆车
    """
    
    # 读取JSON文件
    print(f"正在读取 {json_file}...")
    with open(json_file, 'r', encoding='utf-8') as f:
        od_data = json.load(f)
    
    # 第一遍遍历：计算总车辆数
    if depart_interval is None:
        total_vehicles_estimate = 0
        for origin, destinations in od_data.items():
            for dest_info in destinations:
                weight = dest_info['weight']
                route_edges = dest_info['route']
                if weight > 0 and route_edges and len(route_edges) > 0:
                    total_vehicles_estimate += max(1, int(weight * vehicles_per_weight * scale_factor))
        
        # 根据总车辆数和仿真时长自动计算间隔
        if total_vehicles_estimate > 0:
            depart_interval = sim_duration / total_vehicles_estimate
            print(f"\n📊 自动计算参数:")
            print(f"  预计生成车辆数: {total_vehicles_estimate}")
            print(f"  目标仿真时长: {sim_duration}秒 ({sim_duration/60:.1f}分钟)")
            print(f"  自动计算间隔: {depart_interval:.2f}秒")
        else:
            depart_interval = 30.0
            print(f"⚠️  警告: 无法计算车辆数，使用默认间隔 {depart_interval} 秒")
    
    # ========== 第二步：收集所有有效的OD对 ==========
    od_pairs = []  # 存储所有有效的OD对信息
    skipped = 0
    
    for origin, destinations in od_data.items():
        for dest_info in destinations:
            destination = dest_info['destination']
            route_edges = dest_info['route']
            weight = dest_info['weight']
            
            # 如果权重为0或路由为空，跳过
            if weight <= 0 or not route_edges or len(route_edges) == 0:
                skipped += 1
                continue
            
            # 确保所有边都是字符串
            edges_str = ' '.join(str(edge) for edge in route_edges)
            
            # 如果edges_str为空，跳过
            if not edges_str.strip():
                skipped += 1
                continue
            
            # ✅ 新逻辑：车辆数 = 权重 × 时间槽数 × 每槽车辆数 × 缩放因子
            # 这样time_slots越大，总车流量越大
            base_vehicles = weight * vehicles_per_weight * scale_factor
            num_vehicles = max(1, int(base_vehicles * time_slots * vehicles_per_slot / 60))
            
            od_pairs.append({
                'origin': origin,
                'destination': destination,
                'route': edges_str,
                'num_vehicles': num_vehicles,
                'weight': weight,
                'od_name': f"{origin}->{destination}"
            })
    
    print(f"📊 有效OD对数量: {len(od_pairs)}")
    total_vehicles = sum(od['num_vehicles'] for od in od_pairs)
    print(f"📊 预计总车辆数: {total_vehicles}")
    print(f"📊 平均每时间槽车辆数: {total_vehicles/time_slots:.1f}")
    print(f"📊 平均每秒车辆数: {total_vehicles/sim_duration:.2f}")
    
    # ========== 第三步：为每个OD对独立计算均匀分布的时间点 ==========
    # 关键思想：每个OD对的车辆在整个仿真周期内均匀分布
    # 然后在每个时间切片内，不同OD对的车辆交替出现
    
    slot_duration = sim_duration / time_slots  # 每个时间段的长度
    print(f"📊 时间切片数: {time_slots}, 每个切片: {slot_duration:.2f}秒")
    
    od_vehicle_schedule = []
    vehicle_id = 0
    
    # 方法：对每个OD对，计算其车辆应该出现的时间点
    for od in od_pairs:
        num_vehicles = od['num_vehicles']
        
        # ✅ 关键修改：该OD对的车辆在整个仿真周期内均匀分布
        # 计算每辆车应该在哪个时间切片
        for i in range(num_vehicles):
            # 该OD对的第i辆车应该在第 slot_index 个时间切片
            slot_index = int((i / num_vehicles) * time_slots)
            
            # 在该时间切片内随机选择一个位置（避免所有OD对的车都在切片开始）
            offset = random.random() * slot_duration
            depart_time = slot_index * slot_duration + offset
            
            # 确保不超过仿真时长
            depart_time = min(depart_time, sim_duration - 1)
            
            od_vehicle_schedule.append({
                'depart_time': depart_time,
                'route': od['route'],
                'vehicle_id': vehicle_id,
                'od_pair': od['od_name']
            })
            
            vehicle_id += 1
    
    total_vehicles = len(od_vehicle_schedule)
    print(f"✅ 成功分配 {total_vehicles} 辆车，时间范围覆盖整个仿真周期")
    
    # ========== 第四步：按时间排序，确保车辆按时间顺序生成 ==========
    print(f"\n🔄 按出发时间排序...")
    od_vehicle_schedule.sort(key=lambda x: x['depart_time'])
    
    # 打印前15辆车的信息（调试用）
    print(f"\n📋 前15辆车的出发时间分布：")
    for i, veh in enumerate(od_vehicle_schedule[:15]):
        print(f"  车辆{veh['vehicle_id']}: t={veh['depart_time']:.2f}秒, OD={veh['od_pair'][:40]}")
    
    # 统计时间分布
    time_bins = [0, 60, 120, 180, 240, 300, 600]
    print(f"\n📊 时间段车辆分布：")
    for i in range(len(time_bins)-1):
        start, end = time_bins[i], time_bins[i+1]
        count = sum(1 for v in od_vehicle_schedule if start <= v['depart_time'] < end)
        print(f"  {start}-{end}秒: {count}辆车")
    
    # ========== 第五步：写入XML文件 ==========
    print(f"\n💾 写入XML文件...")
    with open(output_file, 'w', encoding='utf-8') as f:
        # 写入XML头部
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write('<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" ')
        f.write('xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">\n')
        
        # 添加车辆类型定义
        f.write(f'    <vType id="{vehicle_type}" accel="2.6" decel="4.5" sigma="0.5" ')
        f.write('length="5.0" minGap="2.5" maxSpeed="33.33" guiShape="passenger"/>\n')
        
        # 按时间顺序写入所有车辆
        for veh_info in od_vehicle_schedule:
            f.write(f'    <vehicle id="{veh_info["vehicle_id"]}" type="{vehicle_type}" ')
            f.write(f'depart="{veh_info["depart_time"]:.2f}" departLane="best" departSpeed="max">\n')
            f.write(f'        <route edges="{veh_info["route"]}"/>\n')
            f.write(f'    </vehicle>\n')
        
        # 写入结束标签
        f.write('</routes>\n')
    
    max_depart_time = od_vehicle_schedule[-1]['depart_time'] if od_vehicle_schedule else 0
    
    print(f"\n=== 车流生成统计 ===")
    print(f"缩放因子: {scale_factor}")
    print(f"每权重车辆数: {vehicles_per_weight}")
    print(f"时间切片数: {time_slots}")
    print(f"每槽车辆密度: {vehicles_per_slot}")
    print(f"目标仿真时长: {sim_duration}秒 ({sim_duration/60:.1f}分钟)")
    print(f"实际生成车辆: {total_vehicles} 辆")
    print(f"车流时间范围: 0.0 - {max_depart_time:.1f} 秒 ({max_depart_time/60:.1f} 分钟)")
    print(f"平均车辆密度: {total_vehicles/sim_duration*60:.2f} 辆/分钟")
    print(f"平均时间间隔: {sim_duration/total_vehicles:.2f} 秒/辆")
    if max_depart_time > sim_duration:
        print(f"⚠️  警告: 最后一辆车出发时间({max_depart_time:.1f}秒)超过目标仿真时长({sim_duration}秒)")
        print(f"         建议: 减小scale_factor、vehicles_per_weight或vehicles_per_slot")
    if skipped > 0:
        print(f"跳过了 {skipped} 条空路线或零权重路线")
    print(f"输出文件: {output_file}")
    print("✅ 转换完成！车流量随密度参数动态调整")


def main():
    parser = argparse.ArgumentParser(
        description='将JSON格式的OD文件转换为SUMO的.rou.xml车流文件（vehicle方式）'
    )
    parser.add_argument(
        '--input',
        default='data/raw_data/81/od.json',
        help='输入的JSON文件路径'
    )
    parser.add_argument(
        '--output',
        default='/home/sjx/jx/project/sumo-ppo-gnn/cache/81/81.rou.xml',
        help='输出的.rou.xml文件路径'
    )
    parser.add_argument(
        '--vehicles-per-weight',
        type=int,
        default=5,
        help='每个权重单位对应的车辆数（默认: 1）'
    )
    parser.add_argument(
        '--depart-interval',
        type=float,
        default=None,
        help='车辆出发间隔秒数（如果不指定，会根据sim-duration自动计算）'
    )
    parser.add_argument(
        '--sim-duration',
        type=int,
        default=3600,
        help='目标仿真时长（秒），默认3600秒（1小时）'
    )
    parser.add_argument(
        '--time-slots',
        type=int,
        default=60,
        help='时间切片数（默认60），值越大总车流量越大且越均匀，建议30-120'
    )
    parser.add_argument(
        '--vehicles-per-slot',
        type=float,
        default=1.0,
        help='每个OD对在每个时间槽内生成的平均车辆数（默认1.0），建议0.5-2.0'
    )
    parser.add_argument(
        '--vehicle-type',
        type=str,
        default='DEFAULT_VEHTYPE',
        help='车辆类型ID（默认: DEFAULT_VEHTYPE）'
    )
    parser.add_argument(
        '--scale-factor',
        type=float,
        default=1.0,
        help='整体车流缩放因子（默认: 0.5，即减少50%%的车流）'
    )
    
    args = parser.parse_args()
    
    convert_od_to_route_vehicles(
        args.input,
        args.output,
        args.vehicles_per_weight,
        args.depart_interval,
        args.vehicle_type,
        args.scale_factor,
        args.sim_duration,
        args.time_slots,
        args.vehicles_per_slot
    )


if __name__ == '__main__':
    main()
