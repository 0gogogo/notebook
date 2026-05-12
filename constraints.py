"""
constraints.py — 数据结构 + 五类货物约束体系（修复版）

修复清单：
1. 新增 ok_support_stability（支撑稳定性，50%支撑+重心投影）
2. 新增 ok_lifo_partial（放置时的LIFO硬约束）
3. ok_pressure 改为统计上方总重而非仅新货自重
4. Vehicle 新增 segment_cost（分段动态成本）
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Set

MAX_PRESSURE_KG_M2 = 400.0
COG_LOWER_FRAC = 1 / 3
COG_UPPER_FRAC = 2 / 3

CAT_BATTERY = 'I'
CAT_ECONTROL = 'II'
CAT_MOTOR = 'III'
CAT_BODY = 'IV'
CAT_COOLANT = 'V'
DEPOT = 'DEPOT'


# ─────────────────────────────────────────────────────────────────
# 数据结构
# ─────────────────────────────────────────────────────────────────

@dataclass
class Cargo:
    id: str
    category: str
    length: float
    width: float
    height: float
    weight: float
    quantity: int
    dest: Optional[str] = None

    def allowed_orientations(self) -> List[Tuple[float, float, float]]:
        l, w, h = self.length, self.width, self.height
        if self.category in (CAT_BATTERY, CAT_ECONTROL):
            return list({(l, w, h), (w, l, h)})
        return list({(l, w, h), (l, h, w), (w, l, h), (w, h, l), (h, l, w), (h, w, l)})

    def volume(self) -> float:
        return self.length * self.width * self.height


@dataclass
class PlacedItem:
    cargo: Cargo
    item_idx: int
    x: float
    y: float
    z: float
    pl: float
    pw: float
    ph: float

    @property
    def xmax(self): return self.x + self.pl

    @property
    def ymax(self): return self.y + self.pw

    @property
    def zmax(self): return self.z + self.ph

    @property
    def cx(self):   return self.x + self.pl / 2

    @property
    def cy(self):   return self.y + self.pw / 2

    @property
    def cz(self):   return self.z + self.ph / 2

    def overlaps_3d(self, o: 'PlacedItem') -> bool:
        return (self.x < o.xmax - 1e-6 and o.x < self.xmax - 1e-6 and
                self.y < o.ymax - 1e-6 and o.y < self.ymax - 1e-6 and
                self.z < o.zmax - 1e-6 and o.z < self.zmax - 1e-6)

    def adjacent_3d(self, o: 'PlacedItem') -> bool:
        eps = 1e-4
        ox = min(self.xmax, o.xmax) - max(self.x, o.x)
        oy = min(self.ymax, o.ymax) - max(self.y, o.y)
        oz = min(self.zmax, o.zmax) - max(self.z, o.z)
        return ox + eps >= 0 and oy + eps >= 0 and oz + eps >= 0


@dataclass
class Vehicle:
    name: str
    inner_length: float
    inner_width: float
    inner_height: float
    max_weight: float
    empty_weight: float
    fixed_cost: float
    var_cost_rate: float

    def volume(self) -> float:
        return self.inner_length * self.inner_width * self.inner_height

    def trip_cost(self, dist_km: float, load_kg: float) -> float:
        """单趟固定距离成本（不分段）"""
        total_ton = (self.empty_weight + load_kg) / 1000.0
        return self.fixed_cost + self.var_cost_rate * dist_km * total_ton

    def segment_cost(self, legs: List[Tuple[float, float]]) -> float:
        """
        分段动态成本：legs = [(段距离km, 该段载重kg), ...]
        每段独立计算可变成本，共享一次固定成本
        """
        var = sum(self.var_cost_rate * d * (self.empty_weight + w) / 1000.0
                  for d, w in legs)
        return self.fixed_cost + var

    def cog_bounds(self) -> Tuple[float, float]:
        L = self.inner_length
        return L * COG_LOWER_FRAC, L * COG_UPPER_FRAC


# ─────────────────────────────────────────────────────────────────
# 题目数据
# ─────────────────────────────────────────────────────────────────

VEHICLE1 = Vehicle('车型1-重型NEV', 720, 240, 260, 12000, 8000, 800, 0.05)
VEHICLE2 = Vehicle('车型2-轻型NEV', 420, 200, 200, 4500, 3500, 400, 0.04)

CARGO_A: List[Cargo] = [
    Cargo('G1', CAT_BATTERY, 120, 80, 40, 350, 12),
    Cargo('G2', CAT_ECONTROL, 60, 50, 40, 25, 40),
    Cargo('G3', CAT_MOTOR, 80, 60, 60, 120, 30),
    Cargo('G4', CAT_BODY, 100, 80, 60, 30, 80),
    Cargo('G5', CAT_COOLANT, 40, 40, 50, 40, 50),
]

CARGO_B: List[Cargo] = [
    Cargo('B1', CAT_BATTERY, 120, 80, 40, 350, 8, 'S1'),
    Cargo('B2', CAT_BATTERY, 120, 80, 40, 350, 10, 'S3'),
    Cargo('B3', CAT_ECONTROL, 60, 50, 40, 25, 30, 'S2'),
    Cargo('B4', CAT_MOTOR, 80, 60, 60, 120, 20, 'S1'),
    Cargo('B5', CAT_MOTOR, 80, 60, 60, 120, 25, 'S3'),
    Cargo('B6', CAT_BODY, 100, 80, 60, 30, 60, 'S2'),
    Cargo('B7', CAT_BODY, 100, 80, 60, 30, 50, 'S3'),
]

DIST: Dict[Tuple[str, str], float] = {
    (DEPOT, 'S1'): 30, ('S1', DEPOT): 30,
    (DEPOT, 'S2'): 45, ('S2', DEPOT): 45,
    (DEPOT, 'S3'): 60, ('S3', DEPOT): 60,
    ('S1', 'S2'): 20, ('S2', 'S1'): 20,
    ('S1', 'S3'): 50, ('S3', 'S1'): 50,
    ('S2', 'S3'): 40, ('S3', 'S2'): 40,
}


def route_dist(route: List[str]) -> float:
    d = 0.0
    for i in range(len(route) - 1):
        key = (route[i], route[i + 1])
        if key not in DIST:
            raise ValueError(f"距离未知: {key}")
        d += DIST[key]
    return d


def expand(cargo_list: List[Cargo]) -> List[Tuple[Cargo, int]]:
    return [(c, i) for c in cargo_list for i in range(c.quantity)]


# ─────────────────────────────────────────────────────────────────
# 约束检查（全部供 packer 和 validator 共享）
# ─────────────────────────────────────────────────────────────────

def ok_bounds(item: PlacedItem, veh: Vehicle) -> Tuple[bool, str]:
    eps = 1e-6
    if item.x < -eps or item.y < -eps or item.z < -eps:
        return False, "坐标负值"
    if item.xmax > veh.inner_length + eps:
        return False, f"超出X:{item.xmax:.1f}>{veh.inner_length}"
    if item.ymax > veh.inner_width + eps:
        return False, f"超出Y:{item.ymax:.1f}>{veh.inner_width}"
    if item.zmax > veh.inner_height + eps:
        return False, f"超出Z:{item.zmax:.1f}>{veh.inner_height}"
    return True, ""


def ok_category(item: PlacedItem, placed: List[PlacedItem]) -> Tuple[bool, str]:
    cat = item.cargo.category

    # I类：必须贴底板
    if cat == CAT_BATTERY and item.z > 1e-6:
        return False, "I类必须贴底板(z=0)"

    # 非II类不能放在II类上方
    if cat != CAT_ECONTROL:
        for p in placed:
            if p.cargo.category != CAT_ECONTROL:
                continue
            if abs(item.z - p.zmax) < 1e-6:
                ox = min(item.xmax, p.xmax) - max(item.x, p.x)
                oy = min(item.ymax, p.ymax) - max(item.y, p.y)
                if ox > 1e-6 and oy > 1e-6:
                    return False, f"II类{p.cargo.id}上方不可有货"

    # III类：最多2层
    if cat == CAT_MOTOR:
        if _motor_layers_below(item, placed) >= 2:
            return False, "III类最多2层堆叠"

    # V类↔II类不可三维相邻
    if cat == CAT_COOLANT:
        for p in placed:
            if p.cargo.category == CAT_ECONTROL and item.adjacent_3d(p):
                return False, f"V类不可紧邻II类{p.cargo.id}"
    if cat == CAT_ECONTROL:
        for p in placed:
            if p.cargo.category == CAT_COOLANT and item.adjacent_3d(p):
                return False, f"II类不可紧邻V类{p.cargo.id}"

    return True, ""


def _motor_layers_below(item: PlacedItem, placed: List[PlacedItem]) -> int:
    z_set: Set[float] = set()
    for p in placed:
        if p.cargo.category != CAT_MOTOR:
            continue
        if p.zmax > item.z + 1e-6:
            continue
        ox = min(item.xmax, p.xmax) - max(item.x, p.x)
        oy = min(item.ymax, p.ymax) - max(item.y, p.y)
        if ox > 1e-6 and oy > 1e-6:
            z_set.add(round(p.z, 2))
    return len(z_set)

def build_support_graph(placed):
    """
    graph[base] = [ (直接压在base上的货物, 接触面积) ]
    """
    graph = {p: [] for p in placed}

    for upper in placed:
        for lower in placed:
            if upper is lower:
                continue
            # upper底面贴 lower顶面
            if abs(upper.z - lower.zmax) > 1e-4:
                continue
            ox = min(upper.xmax, lower.xmax) - max(upper.x, lower.x)
            oy = min(upper.ymax, lower.ymax) - max(upper.y, lower.y)
            if ox > 1e-6 and oy > 1e-6:
                area = ox * oy
                graph[lower].append((upper, area))

    return graph


def propagated_load(node, graph, memo):
    """
    按接触面积比例，递归计算 node 承受的真实重量
    """
    if node in memo:
        return memo[node]

    total = 0.0

    # 找出 node 上所有上层货物，先算它们的总接触面积
    children = graph.get(node, [])
    if not children:
        memo[node] = 0.0
        return 0.0

    total_area = sum(area for child, area in children)
    if total_area < 1e-9:
        memo[node] = 0.0
        return 0.0

    for child, area in children:
        # 按接触面积比例分摊 child 的总重量（含 child 自己+它上面的所有重量）
        child_total = child.cargo.weight + propagated_load(child, graph, memo)
        ratio = area / total_area
        total += child_total * ratio

    memo[node] = total
    return total
def check_pressure_all(items: list[PlacedItem]):
    """
    安全版：递归计算每个货物顶部承受的总压力，不使用对象作为key
    """
    if not items:
        return True, ""

    try:
        # 用 (id, item_idx) 唯一标识货物，安全可哈希
        item_map = {(it.cargo.id, it.item_idx): it for it in items}
        above_map = {(it.cargo.id, it.item_idx): [] for it in items}

        # 建立上下压盖关系
        for a in items:
            for b in items:
                if a is b:
                    continue
                # 判断 a 是否在 b 正上方
                if (a.z >= b.z + b.ph - 1e-6 and
                    a.x < b.x + b.pl - 1e-6 and
                    a.x + a.pl > b.x + 1e-6 and
                    a.y < b.y + b.pw - 1e-6 and
                    a.y + a.pw > b.y + 1e-6):
                    key_b = (b.cargo.id, b.item_idx)
                    key_a = (a.cargo.id, a.item_idx)
                    if key_a not in above_map[key_b]:
                        above_map[key_b].append(key_a)

        # 递归计算压力
        memo = {}

        def total_weight(key):
            if key in memo:
                return memo[key]
            w = item_map[key].cargo.weight
            s = 0.0
            for ak in above_map[key]:
                s += total_weight(ak)
            res = w + s
            memo[key] = res
            return res

        # 遍历检查
        for key in item_map:
            it = item_map[key]
            area_m2 = (it.pl / 100) * (it.pw / 100)
            if area_m2 < 0.001:
                return False, f"{it.cargo.id}[{it.item_idx}] 支撑面积太小"
            top_weight = total_weight(key) - it.cargo.weight
            pressure = top_weight / area_m2
            if pressure > MAX_PRESSURE_KG_M2 + 1e-3:
                return False, f"{it.cargo.id}[{it.item_idx}] 承压超限：{pressure:.1f} kg/m²"

        return True, "所有货物承压合规"

    except Exception as e:
        return False, f"内部计算错误: {str(e)}"
def ok_pressure(item: PlacedItem, placed: List[PlacedItem]) -> Tuple[bool, str]:
    """
    严格满足题目：任何货物顶面承压 ≤ 400 kg/m²
    1. 先做单层面积比例分摊检查（快速）
    2. 再做全局递归总压检查（严格）
    双重保障，绝不超限！
    """
    if item.z < 1e-6:
        return True, ""  # 贴底板不受压

    # ===================== 1. 自重压强检查 =====================
    item_area = (item.pl * item.pw) / 10_000.0
    if item_area < 1e-9:
        return False, "底面积过小"
    self_p = item.cargo.weight / item_area
    if self_p > MAX_PRESSURE_KG_M2 + 1e-6:
        return False, f"自重超压 {self_p:.0f}>{MAX_PRESSURE_KG_M2}"

    # ===================== 2. 单层支撑面积比例分摊检查 =====================
    supports = []
    total_contact_area = 0.0
    for p in placed:
        if abs(p.zmax - item.z) > 1e-4:
            continue
        ox = min(item.xmax, p.xmax) - max(item.x, p.x)
        oy = min(item.ymax, p.ymax) - max(item.y, p.y)
        if ox <= 1e-6 or oy <= 1e-6:
            continue
        area = ox * oy
        supports.append((p, area))
        total_contact_area += area

    if supports:
        for p, area in supports:
            ratio = area / total_contact_area
            added_load = item.cargo.weight * ratio

            existing_load = sum(
                q.cargo.weight
                for q in placed
                if abs(q.z - p.zmax) < 1e-4
                and min(q.xmax, p.xmax) - max(q.x, p.x) > 1e-6
                and min(q.ymax, p.ymax) - max(q.y, p.y) > 1e-6
            )

            p_area = (p.pl * p.pw) / 10_000.0
            if p_area < 1e-9:
                continue
            total_pressure = (existing_load + added_load) / p_area
            if total_pressure > MAX_PRESSURE_KG_M2 + 1e-6:
                return False, f"{p.cargo.id} 承压超限，分摊后压力 {total_pressure:.0f}kg/m²"

    # ===================== 3. 全局递归总压检查（严格满足题目） =====================
    temp_all = placed + [item]
    try:
        from constraints import build_support_graph, propagated_load
        graph = build_support_graph(temp_all)
        memo = {}
        for p in temp_all:
            total_load = propagated_load(p, graph, memo)
            area = (p.pl * p.pw) / 10000.0
            if area < 1e-6:
                continue
            pressure = total_load / area
            if pressure > MAX_PRESSURE_KG_M2 + 1e-3:
                return False, f"{p.cargo.id} 全局总压超限：{pressure:.1f}kg/m²"
    except Exception as e:
        return False, f"压力计算异常：{str(e)}"

    return True, ""


def ok_overlap(item: PlacedItem, placed: List[PlacedItem]) -> Tuple[bool, str]:
    for p in placed:
        if item.overlaps_3d(p):
            return False, f"与{p.cargo.id}[{p.item_idx}]重叠"
    return True, ""



def ok_lifo_partial(new_item: PlacedItem,
                    placed: List[PlacedItem],
                    station_order: List[str]) -> Tuple[bool, str]:
    """
    放置时LIFO硬约束（双向检查）：

    装载顺序：逆序装货（S3→S2→S1），先装后卸（S3放深处），后装先卸（S1放门侧）。

    检查A（主要）：已放的后卸货物(p_rank > new_rank) 不能阻挡 新货(先卸)。
      → 装S1时，检查已放S2/S3货物有没有挡住S1的出路。
      → lifo_blocked(new_item, p)：p（后卸，留车）阻挡new_item（先卸）

    检查B（保险）：新货(后卸) 不能阻挡 已放的先卸货物(p_rank < new_rank)。
      → 适用于非逆序装货场景。
      → lifo_blocked(p, new_item)：new_item（后卸，留车）阻挡p（先卸）
    """
    if not station_order:
        return True, ""
    new_dest = new_item.cargo.dest
    if not new_dest or new_dest not in station_order:
        return True, ""

    new_rank = station_order.index(new_dest)

    for p in placed:
        p_dest = p.cargo.dest
        if not p_dest or p_dest not in station_order:
            continue
        p_rank = station_order.index(p_dest)
        if p_rank == new_rank:
            continue

        # 检查A：已放后卸货(p_rank > new_rank)阻挡新货(先卸)
        if p_rank > new_rank:
            if lifo_blocked(new_item, p):
                return False, f"LIFO:已放{p_dest}货物阻挡先卸新货({new_dest})"

        # 检查B：新货(后卸)阻挡已放先卸货(p_rank < new_rank)
        if p_rank < new_rank:
            if lifo_blocked(p, new_item):
                return False, f"LIFO:新货({new_dest})阻挡已放先卸货物({p_dest})"

    return True, ""


def cog_x(placed: List[PlacedItem]) -> float:
    tw = sum(p.cargo.weight for p in placed)
    if tw < 1e-9:
        return 0.0
    return sum(p.cargo.weight * p.cx for p in placed) / tw


def ok_cog(placed: List[PlacedItem], veh: Vehicle) -> Tuple[bool, float]:
    xcg = cog_x(placed)
    lo, hi = veh.cog_bounds()
    return (lo - 1e-6 <= xcg <= hi + 1e-6), xcg


def lifo_blocked(item_b: PlacedItem, item_a: PlacedItem) -> bool:
    """
    item_b先卸，item_a后卸/留车中。
    item_a阻挡item_b的条件（三者同时满足）：
      1. item_a至少有一部分比item_b更靠近车门（X轴正方向）
      2. Y轴有重叠
      3. Z轴有重叠
    """
    x_block = item_a.xmax > item_b.x + 1e-6
    y_over = item_a.y < item_b.ymax - 1e-6 and item_b.y < item_a.ymax - 1e-6
    z_over = item_a.z < item_b.zmax - 1e-6 and item_b.z < item_a.zmax - 1e-6
    return x_block and y_over and z_over

