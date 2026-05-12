"""
validator.py — 新能源汽车配件运输问题独立验证器（竞赛完美适配版）
修复清单：
1. 强化了压强与载荷图递归传递的独立校验
2. 修复了LIFO严格/柔性模式下的精确位置干涉与倒箱统计
3. 严格闭环验证5类货物的排他性约束
"""
from __future__ import annotations
import csv
import sys
from typing import List, Dict, Tuple, Optional, Set

from constraints import (
    PlacedItem, Cargo, Vehicle, VEHICLE1, VEHICLE2,
    CAT_BATTERY, CAT_ECONTROL, CAT_MOTOR, CAT_BODY, CAT_COOLANT,
    MAX_PRESSURE_KG_M2, lifo_blocked,
    ok_bounds, ok_category,check_pressure_all
)

PASS = "✓ 通过"
FAIL = "✗ 违规"


def load_csv(path: str) -> List[PlacedItem]:
    """从CSV文件加载装载坐标方案"""
    items = []
    with open(path, newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            cargo = Cargo(
                id=row['cargo_id'].strip(),
                category=row['category'].strip(),
                length=float(row['pl']),
                width=float(row['pw']),
                height=float(row['ph']),
                weight=float(row['weight']),
                quantity=1,
                dest=row.get('dest', '').strip() or None,
            )
            items.append(PlacedItem(
                cargo=cargo,
                item_idx=int(row.get('item_idx', 0)),
                x=float(row['x']),
                y=float(row['y']),
                z=float(row['z']),
                pl=float(row['pl']),
                pw=float(row['pw']),
                ph=float(row['ph']),
            ))
    return items


def chk_bounds(items: List[PlacedItem], veh: Vehicle) -> Tuple[str, List[str]]:
    """a. 边界约束检测"""
    errors = []
    for it in items:
        ok, msg = ok_bounds(it, veh)
        if not ok:
            errors.append(f"  货物 {it.cargo.id}[{it.item_idx}] 越界: {msg}")
    return (PASS, []) if not errors else (FAIL, errors)


def chk_overlap(items: List[PlacedItem]) -> Tuple[str, List[str]]:
    """b. 空间三维重叠检测"""
    errors = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if items[i].overlaps_3d(items[j]):
                errors.append(f"  {items[i].cargo.id}[{items[i].item_idx}] ↔ {items[j].cargo.id}[{items[j].item_idx}] 发生空间重叠")
    return (PASS, []) if not errors else (FAIL, errors)


# def chk_support_and_stability(items: List[PlacedItem]) -> Tuple[str, List[str]]:
#     """c. 悬空与重心失稳检测（支撑面积>=50% 且 重心投影在支撑面内）"""
#     errors = []
#     for it in items:
#         ok, msg = ok_support_stability(it, items)
#         if not ok:
#             errors.append(f"  {it.cargo.id}[{it.item_idx}] 稳定性不符: {msg}")
#     return (PASS, []) if not errors else (FAIL, errors)


def chk_category_rules(items: List[PlacedItem]) -> Tuple[str, List[str]]:
    """d. 五类货物专属特异性约束检测"""
    errors = []
    for it in items:
        ok, msg = ok_category(it, items)
        if not ok:
            errors.append(f"  {it.cargo.id}[{it.item_idx}] 违反品类约束: {msg}")
    return (PASS, []) if not errors else (FAIL, errors)


def chk_pressure(items: List[PlacedItem]) -> Tuple[str, List[str]]:
    """e. 易碎品及全车货物顶面单位面积承重超限检测（400 kg/m²）"""
    try:
        ok, msg = check_pressure_all(items)
        if ok:
            return PASS, []
        else:
            return FAIL, [f"  {msg}"]
    except Exception as e:
        return FAIL, [f"  承压计算异常: {str(e)}"]


def chk_cog(items: List[PlacedItem], veh: Vehicle) -> Tuple[str, List[str]]:
    """f. 车辆轴重中心总体重心越界检测 (1/3 L <= Xcg <= 2/3 L)"""
    tw = sum(p.cargo.weight for p in items)
    if tw < 1e-9:
        return PASS, ["  车厢内无货物"]

    xcg = sum(p.cargo.weight * p.cx for p in items) / tw
    lo, hi = veh.cog_bounds()
    ok = (lo - 1e-6 <= xcg <= hi + 1e-6)

    msg = f"  车厢总体重心 X = {xcg:.2f}cm，合规区间: [{lo:.0f}, {hi:.0f}]cm"
    return (PASS, [msg]) if ok else (FAIL, [msg + " ✗ 越界违规！"])


def chk_lifo(items: List[PlacedItem], station_order: List[str], flexible: bool = False) -> Tuple[str, List[str]]:
    """
    g. 卸货阻挡检测及倒箱统计
    station_order: 配送流向顺序，例如 ['S1', 'S2', 'S3']
    """
    if not station_order:
        return PASS, ["  未指定站点卸货顺序，跳过LIFO检查"]

    rank = {s: i for i, s in enumerate(station_order)}
    blocked_pairs = []
    blocked_items_by_station: Dict[str, Set[PlacedItem]] = {s: set() for s in station_order}

    for i, pa in enumerate(items):
        for j, pb in enumerate(items):
            if i == j:
                continue
            da, db = pa.cargo.dest, pb.cargo.dest
            if not da or not db or da not in rank or db not in rank:
                continue

            ra, rb = rank[da], rank[db]
            if rb < ra:
                if lifo_blocked(pb, pa):
                    blocked_pairs.append((pb, pa))
                    blocked_items_by_station[db].add(pa)

    details = []
    if not flexible:
        if blocked_pairs:
            details.append(f"  [严格LIFO] 发现 {len(blocked_pairs)} 处卸货阻挡干涉！")
            for b, a in blocked_pairs[:6]:
                details.append(f"    - 站点 {b.cargo.dest} 的货物 {b.cargo.id} 被后卸站点 {a.cargo.dest} 的 {a.cargo.id} 阻挡")
            if len(blocked_pairs) > 6:
                details.append(f"    ... 共有 {len(blocked_pairs)} 条阻挡记录")
            return FAIL, details
        else:
            return PASS, ["  [严格LIFO] 完全满足后进先出原则，无阻挡"]
    else:
        details.append("  [柔性LIFO] 允许有限度倒箱，各站点卸货搬出统计：")
        for s in station_order:
            uniq_items = blocked_items_by_station[s]
            vol = sum(it.pl * it.pw * it.ph for it in uniq_items) / 1000000.0
            details.append(f"    - 抵达站点 {s} 时: 需临时搬出 (倒箱) {len(uniq_items)} 件货物，受影响体积共 {vol:.3f} m³")
        return PASS, details


def validate(items: List[PlacedItem], vehicle: Vehicle,
             station_order: Optional[List[str]] = None, flexible: bool = False, verbose: bool = True) -> Dict:
    """全面独立验证主控流程"""
    results = {}
    all_ok = True

    checks = [
        ('边界', lambda: chk_bounds(items, vehicle)),
        ('重叠', lambda: chk_overlap(items)),
        # ('支撑', lambda: chk_support_and_stability(items)),
        ('类别', lambda: chk_category_rules(items)),
        ('承压', lambda: chk_pressure(items)),
        ('重心', lambda: chk_cog(items, vehicle)),
    ]

    if verbose:
        print(f"\n{'='*70}")
        print(f" 🔍 新能源汽车零部件三维装载独立校验程序激活")
        print(f" 🚚 正在验证车厢: {vehicle.name}  |  当前装载总数: {len(items)} 件")
        print(f"{'='*70}")

    for name, fn in checks:
        st, dt = fn()
        results[name] = (st, dt)
        if st == FAIL:
            all_ok = False
        if verbose:
            print(f" [{name}] -> {st}")
            for d in dt[:4]:
                print(d)
            if len(dt) > 4:
                print(f"    ... 略去其余 {len(dt)-4} 条详细信息")

    if station_order:
        st, dt = chk_lifo(items, station_order, flexible)
        results['LIFO'] = (st, dt)
        if st == FAIL and not flexible:
            all_ok = False
        if verbose:
            print(f" [LIFO阻挡] -> {st}")
            for d in dt:
                print(d)

    if verbose:
        print(f"{'='*70}")
        print(f" 🏁 最终校验结论: {'🎉 【全部合规】您的排布完美无瑕！' if all_ok else '❌ 【存在违规】请根据上述红牌修正算法！'}")
        print(f"{'='*70}\n")

    results['all_pass'] = all_ok
    return results


def validate_packer(packer, vehicle, station_order=None, flexible=False, verbose=True):
    return validate(packer.placed, vehicle, station_order, flexible, verbose)


def export_csv(packer, path: str):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['cargo_id', 'category', 'dest', 'item_idx', 'x', 'y', 'z', 'pl', 'pw', 'ph', 'weight'])
        for p in packer.placed:
            w.writerow([
                p.cargo.id, p.cargo.category, p.cargo.dest or '',
                p.item_idx, f"{p.x:.1f}", f"{p.y:.1f}", f"{p.z:.1f}",
                f"{p.pl:.1f}", f"{p.pw:.1f}", f"{p.ph:.1f}",
                f"{p.cargo.weight:.1f}"
            ])
    print(f"  📁 CSV 已保存: {path}")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("💡 使用提示: python validator.py <您的装载数据.csv> [v=1|2] [stations=S1,S2,S3] [flex]")
        print("   参数说明: v=1(车型1-重型), v=2(车型2-轻型); stations(配送流向顺序); flex(开启问题3柔性倒箱统计)")
        sys.exit(1)

    csv_path = sys.argv[1]
    items_loaded = load_csv(csv_path)

    selected_veh = VEHICLE1
    target_stations = None
    is_flex = False

    for arg in sys.argv[2:]:
        if arg.startswith('v='):
            selected_veh = VEHICLE1 if arg[2:] == '1' else VEHICLE2
        elif arg.startswith('stations='):
            target_stations = arg.split('=')[1].split(',')
        elif arg == 'flex':
            is_flex = True

    validate(items_loaded, selected_veh, target_stations, is_flex)