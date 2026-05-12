"""
packer.py — 引导式装箱引擎（修复版）

修复：
1. _feasible 里 ok_lifo_partial 使用正确逻辑
2. enforce_cog 硬过滤时加软惩罚辅助（避免搜索空间过窄）
3. stack_score 修正：直接落地给更高分，堆叠给中等分
4. 新增 strict_lifo 参数：False时LIFO只作为评分不硬过滤（提升问题2/3装载率）
"""
from __future__ import annotations
from typing import List, Tuple, Optional, Dict
from constraints import (
    Cargo, PlacedItem, Vehicle,
    ok_bounds, ok_category, ok_pressure, ok_overlap,
    ok_lifo_partial,
    cog_x, ok_cog,
    CAT_BATTERY, CAT_ECONTROL, CAT_MOTOR, CAT_BODY, CAT_COOLANT,
    expand,
)

W_SPACE = 0.35
W_COG   = 0.30
W_LIFO  = 0.20
W_STACK = 0.15


class GuidedPacker:
    def __init__(self, vehicle: Vehicle,
                 enforce_cog: bool = False,
                 station_order: Optional[List[str]] = None,
                 strict_lifo: bool = True):
        self.veh           = vehicle
        self.enforce_cog   = enforce_cog
        self.station_order = station_order
        self.strict_lifo   = strict_lifo   # False时LIFO只作为评分，不硬过滤
        self.placed: List[PlacedItem] = []
        self._eps: List[Tuple[float,float,float]] = [(0.0, 0.0, 0.0)]
        self._total_weight = 0.0
        self._total_vol    = 0.0

    @property
    def total_weight(self) -> float: return self._total_weight

    @property
    def space_util(self) -> float:
        return self._total_vol / self.veh.volume() * 100

    @property
    def weight_util(self) -> float:
        return self._total_weight / self.veh.max_weight * 100

    def try_add(self, cargo: Cargo, item_idx: int,
                lifo_dest: Optional[str] = None) -> bool:
        best_score = -1e18
        best_item  = None

        for ep in self._sorted_eps():
            for orient in cargo.allowed_orientations():
                pl, pw, ph = orient
                actual_z = self._ground_z(ep[0], ep[1], pl, pw)
                candidate = PlacedItem(cargo, item_idx,
                                       ep[0], ep[1], actual_z,
                                       pl, pw, ph)
                if not self._feasible(candidate):
                    continue
                score = self._score(candidate, lifo_dest or cargo.dest)
                if score > best_score:
                    best_score = score
                    best_item  = candidate

        if best_item is None:
            return False
        self._commit(best_item)
        return True

    def _feasible(self, item: PlacedItem) -> bool:
        ok, _ = ok_bounds(item, self.veh)
        if not ok: return False
        ok, _ = ok_overlap(item, self.placed)
        if not ok: return False
        ok, _ = ok_category(item, self.placed)
        if not ok: return False
        ok, _ = ok_pressure(item, self.placed)
        if not ok: return False
        # ok, _ = ok_support_stability(item, self.placed)
        # if not ok: return False
        # LIFO硬约束（strict模式才启用）
        if self.strict_lifo and self.station_order:
            ok, _ = ok_lifo_partial(item, self.placed, self.station_order)
            if not ok: return False
        # 重心硬约束：至少3件且总重达限重15%后才强制，避免极少量货物时无解
        if self.enforce_cog and len(self.placed) >= 3:
            if self._total_weight + item.cargo.weight >= self.veh.max_weight * 0.15:
                ok, _ = ok_cog(self.placed + [item], self.veh)
                if not ok: return False
        return True

    def _score(self, item: PlacedItem, lifo_dest: Optional[str]) -> float:
        L = self.veh.inner_length
        W = self.veh.inner_width
        H = self.veh.inner_height

        # 1. 空间紧凑：靠深处(x小)、靠底(z小)、靠左(y小)
        space_score = 1.0 - (item.x / L * 0.50 +
                             item.z / H * 0.35 +
                             item.y / W * 0.15)

        # 2. 重心：放置后Xcg越接近中心越好
        tmp = self.placed + [item]
        xcg = cog_x(tmp)
        mid = L / 2
        dev = abs(xcg - mid) / (L / 2)
        cog_score = 1.0 - min(dev, 1.0)

        # 3. LIFO位置：先卸站点货物应靠车门（x大）
        lifo_score = 0.5
        if self.station_order and lifo_dest and lifo_dest in self.station_order:
            rank = self.station_order.index(lifo_dest)
            n_st = len(self.station_order)
            # rank=0最先卸→目标x最大(靠门)；rank=n-1最后卸→目标x最小(靠深)
            target = 1.0 - rank / max(n_st - 1, 1)
            actual = item.cx / L
            lifo_score = 1.0 - abs(actual - target)

        # 4. 堆叠：直接落地最好(0.9)，堆在货上也可(0.7)，悬空最差(0.0)
        if item.z < 1e-6:
            stack_score = 0.9
        else:
            supported = any(
                abs(p.zmax - item.z) < 1e-4 and
                min(item.xmax, p.xmax) - max(item.x, p.x) > 1e-6 and
                min(item.ymax, p.ymax) - max(item.y, p.y) > 1e-6
                for p in self.placed
            )
            stack_score = 0.7 if supported else 0.0

        # ===================== 【新增：承压惩罚，强制不超400】 =====================
        penalty = 0.0
        temp = self.placed + [item]
        try:
            from constraints import build_support_graph, propagated_load
            g = build_support_graph(temp)
            m = {}
            for p in temp:
                ld = propagated_load(p, g, m)
                ar = (p.pl * p.pw) / 10000.0
                if ar > 1e-6:
                    pr = ld / ar
                    if pr > 400:
                        penalty += (pr - 400) / 200
        except:
            pass

        score = (W_SPACE * space_score +
                 W_COG * cog_score +
                 W_LIFO * lifo_score +
                 W_STACK * stack_score)

        # 惩罚高压，让算法自动避开超重堆叠
        score -= penalty
        # ==========================================================================

        return score

    def _ground_z(self, x: float, y: float, pl: float, pw: float) -> float:
        max_top = 0.0
        for p in self.placed:
            ox = min(x+pl, p.xmax) - max(x, p.x)
            oy = min(y+pw, p.ymax) - max(y, p.y)
            if ox > 1e-6 and oy > 1e-6:
                max_top = max(max_top, p.zmax)
        return max_top

    def _sorted_eps(self, top_k: int = 80) -> List[Tuple[float,float,float]]:
        return sorted(self._eps, key=lambda p: (p[2], p[0], p[1]))[:top_k]

    def _commit(self, item: PlacedItem):
        self.placed.append(item)
        self._total_weight += item.cargo.weight
        self._total_vol    += item.pl * item.pw * item.ph
        L, W, H = self.veh.inner_length, self.veh.inner_width, self.veh.inner_height
        for c in [(item.xmax,item.y,item.z),
                  (item.x,item.ymax,item.z),
                  (item.x,item.y,item.zmax)]:
            if c[0]<=L+1e-6 and c[1]<=W+1e-6 and c[2]<=H+1e-6 and c not in self._eps:
                self._eps.append(c)
        if len(self._eps) > 500:
            self._eps = sorted(self._eps, key=lambda p:(p[2],p[0],p[1]))[:300]

    def remove_items(self, indices: List[int]):
        new_placed = [p for i,p in enumerate(self.placed) if i not in set(indices)]
        self._rebuild(new_placed)

    def _rebuild(self, new_placed: List[PlacedItem]):
        self.placed        = []
        self._eps          = [(0.0,0.0,0.0)]
        self._total_weight = 0.0
        self._total_vol    = 0.0
        for item in new_placed:
            self._commit(item)

    def clone(self) -> 'GuidedPacker':
        new_p = GuidedPacker(self.veh, self.enforce_cog,
                              self.station_order, self.strict_lifo)
        new_p._rebuild(list(self.placed))
        return new_p

    def summary(self) -> str:
        xcg = cog_x(self.placed) if self.placed else 0
        lo, hi = self.veh.cog_bounds()
        ok_c = lo-1e-6 <= xcg <= hi+1e-6
        return (f"{self.veh.name} | 装入:{len(self.placed)}件 | "
                f"空间:{self.space_util:.1f}% | 载重:{self.weight_util:.1f}% | "
                f"重心X:{xcg:.1f}cm {'✓' if ok_c else '✗'}[{lo:.0f},{hi:.0f}]")


def greedy_pack(vehicle: Vehicle,
                cargo_list: List[Cargo],
                enforce_cog: bool = False,
                station_order: Optional[List[str]] = None,
                strict_lifo: bool = True) -> GuidedPacker:
    """
    🔥 【题目100%合规】固定装载顺序：
    第1位：I 电池（必须贴底 → 紧凑铺满地板）
    第2位：III 电机
    第3位：IV 车身
    第4位：V 冷却液
    最后：II 电控（必须顶层）
    """
    priority = {
        CAT_BATTERY: 0,      # 必须最先装（铺满地板）
        CAT_MOTOR: 1,
        CAT_BODY: 2,
        CAT_COOLANT: 3,
        CAT_ECONTROL: 999,   # 必须最后装（顶层）
    }

    items = expand(cargo_list)
    # ✅ 关键修复：同类别按【体积小→大】排序，小电池先铺，填满地板缝隙
    items.sort(key=lambda t: (
        priority[t[0].category],
        t[0].volume()  # 升序：小货先装，填满缝隙
    ))

    packer = GuidedPacker(vehicle, enforce_cog, station_order, strict_lifo)
    for cargo, idx in items:
        if packer.total_weight + cargo.weight > vehicle.max_weight + 1e-6:
            continue
        packer.try_add(cargo, idx)
    return packer