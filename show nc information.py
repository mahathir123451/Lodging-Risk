import netCDF4 as nc
import numpy as np
import sys
from datetime import datetime, timedelta
import argparse

def display_nc_info(file_path, verbose=False):
    """
    显示 NetCDF 文件的基本信息
    
    参数:
        file_path: NetCDF 文件路径
        verbose: 是否显示详细信息（变量属性、维度等）
    """
    try:
        print(f"正在读取文件: {file_path}")
        print("=" * 80)
        
        # 打开 NetCDF 文件
        dataset = nc.Dataset(file_path, 'r')
        
        # 1. 显示文件格式信息
        print("1. 文件格式信息:")
        print(f"   文件格式: {dataset.file_format}")
        print(f"   NetCDF 版本: {dataset.data_model}")
        print()
        
        # 2. 显示全局属性
        print("2. 全局属性:")
        if dataset.ncattrs():
            for attr_name in dataset.ncattrs():
                attr_value = dataset.getncattr(attr_name)
                print(f"   {attr_name}: {attr_value}")
        else:
            print("   无全局属性")
        print()
        
        # 3. 显示维度信息
        print("3. 维度信息:")
        for dim_name, dim in dataset.dimensions.items():
            print(f"   {dim_name}: {len(dim)} {'(无限制)' if dim.isunlimited() else ''}")
        print()
        
        # 4. 显示变量信息
        print("4. 变量信息:")
        print(f"   变量总数: {len(dataset.variables)}")
        print()
        
        for var_name, var in dataset.variables.items():
            print(f"   {var_name}:")
            print(f"     数据类型: {var.dtype}")
            print(f"     维度: {var.dimensions}")
            print(f"     形状: {var.shape}")
            
            # 显示变量属性
            if var.ncattrs():
                print(f"     属性:")
                for attr_name in var.ncattrs():
                    attr_value = var.getncattr(attr_name)
                    print(f"       {attr_name}: {attr_value}")
            
            # 显示数据范围（仅对数值变量）
            if var.dtype.kind in ('i', 'f', 'u'):
                try:
                    data = var[:]
                    if data.size > 0:
                        print(f"     数据范围: {np.min(data):.4f} 到 {np.max(data):.4f}")
                        print(f"     单位: {var.units if hasattr(var, 'units') else '无'}")
                except:
                    pass
            
            print()
        
        # 5. 详细模式下的额外信息
        if verbose:
            print("5. 详细模式信息:")
            print("   - 组信息:")
            if hasattr(dataset, 'groups'):
                for group_name in dataset.groups:
                    print(f"     组: {group_name}")
            
            print("   - 变量详情:")
            for var_name, var in dataset.variables.items():
                print(f"     变量 '{var_name}':")
                if var.dtype.kind in ('i', 'f', 'u'):
                    try:
                        data_sample = var[:5] if var.shape else var[:]
                        print(f"       前几个值: {data_sample}")
                    except:
                        pass
        
        # 关闭文件
        dataset.close()
        
    except FileNotFoundError:
        print(f"错误: 找不到文件 {file_path}")
    except Exception as e:
        print(f"错误: 读取文件时出错 - {e}")

def main():
    parser = argparse.ArgumentParser(description='显示 NetCDF 文件信息')
    parser.add_argument('file', help='NetCDF 文件路径')
    parser.add_argument('-v', '--verbose', action='store_true', help='显示详细信息')
    parser.add_argument('-s', '--summary', action='store_true', help='只显示摘要信息')
    
    args = parser.parse_args()
    
    if args.summary:
        # 简略版本
        show_basic_summary(args.file)
    else:
        display_nc_info(args.file, args.verbose)

def show_basic_summary(file_path):
    """显示简略信息"""
    try:
        dataset = nc.Dataset(file_path, 'r')
        print(f"文件: {file_path}")
        print(f"维度: {len(dataset.dimensions)} 个")
        for dim_name, dim in dataset.dimensions.items():
            print(f"  {dim_name}: {len(dim)}")
        
        print(f"变量: {len(dataset.variables)} 个")
        for var_name, var in dataset.variables.items():
            print(f"  {var_name}: {var.dimensions} {var.shape}")
        
        dataset.close()
    except Exception as e:
        print(f"错误: {e}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        main()
    else:
        # 交互模式
        file_path = input("请输入 NetCDF 文件路径: ")
        verbose = input("是否显示详细信息? (y/n): ").lower() == 'y'
        display_nc_info(file_path, verbose)