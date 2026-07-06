from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple, TypedDict

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from buffer_manager import BufferManager


# ---------------------------------------------------------------------------
# 입출력 스키마  (수정 금지)
# ---------------------------------------------------------------------------

class BoxInput(TypedDict):
    step: int
    id: int
    size: List[float]   # [length, width, height]
    mass: float


class PlacedBox(TypedDict):
    step: int
    id: int
    size: List[float]
    mass: float
    position: List[float]
    rotation: int       # 0 또는 90


class RunResult(TypedDict):
    buffer_size: int
    sequence: List[PlacedBox]
    terminated: bool
    terminated_step: Optional[int]
    finished_by_user: bool


# ---------------------------------------------------------------------------
# 설정 dataclass  (수정 금지)
# ---------------------------------------------------------------------------

@dataclass
class PalletConfig:
    length: float
    width: float
    height: float


# ---------------------------------------------------------------------------
# 참가자 개발 영역
# ---------------------------------------------------------------------------

@dataclass
class AlgorithmConfig:
    allow_rotation: bool
    buffer_size: int


class Palletizer:
    """
    높이맵(Heightmap) + 격자 스캔 기반 팔레타이저.

    배치 점수 (낮을수록 좋음):
      z_floor + dist_from_wall*5e-5 + (rows+cols)*1e-5

    버퍼 선택:
      z * 10 - volume   낮은 z 우선, 동점이면 큰 부피 선택
    """

    GRID: float = 0.005   # 5mm 해상도 (미터 단위)

    def __init__(self, pallet_cfg: PalletConfig, algo_cfg: AlgorithmConfig) -> None:
        self.pallet = pallet_cfg
        self.algo = algo_cfg
        self._reset_state()

    def _reset_state(self) -> None:
        g = self.GRID
        self.nx = int(self.pallet.length / g)   # 240
        self.ny = int(self.pallet.width / g)    # 200
        self.heightmap = np.zeros((self.nx, self.ny), dtype=np.float32)

        self.sequence: List[PlacedBox] = []
        self.finished = False
        self.terminated_step: Optional[int] = None
        self.finished_by_user = False

    # -----------------------------------------------------------------------
    # 참가자 수정 가능 함수
    # -----------------------------------------------------------------------

    def should_finish(self, current_buffer: List[BoxInput]) -> bool:
        return False

    # -----------------------------------------------------------------------
    # 내부 헬퍼
    # -----------------------------------------------------------------------

    def _candidate_orientations(
        self, size: List[float],
    ) -> List[Tuple[Tuple[float, float, float], int]]:
        sx, sy, sz = float(size[0]), float(size[1]), float(size[2])
        candidates = [((sx, sy, sz), 0)]
        if self.algo.allow_rotation:
            candidates.append(((sy, sx, sz), 90))
        return candidates

    def _find_position(
        self, box: BoxInput,
    ) -> Optional[Tuple[float, float, float, Tuple[float, float, float], int]]:
        """
        배치 위치 탐색.

        점수 = z_floor + spread * W_SPREAD + tiebreak

        spread = z_floor - z_min  (풋프린트 내 최대-최소 높이 차)
          - 0   : 완전 평탄 지지면 → 100% 안정
          - 작음: 미세한 단차 → 안정
          - 큰값: 공중에 떠있는 영역이 큼 → 불안정

        W_SPREAD = 1.0 (기본). 높이면 안정성↑ 적재율↓, 낮추면 반대.

        z_min 계산: windows.min() — 이미 실행한 windows.max()와 완전히 동일한 비용.
        5-포인트/중앙 체크는 fallback 오작동(더 높은 위치 선택)을 유발했으므로 제거.
        """
        W_SPREAD = 1.0   # ← 조정 파라미터

        g = self.GRID
        best = None
        best_score = float('inf')
        mean_h = float(self.heightmap.mean())

        for (dx, dy, dz), rotation in self._candidate_orientations(box["size"]):
            cx = int(np.ceil(dx / g))
            cy = int(np.ceil(dy / g))
            if cx > self.nx or cy > self.ny:
                continue

            windows   = sliding_window_view(self.heightmap, (cx, cy))
            z_floor   = windows.max(axis=(2, 3))
            z_min_arr = windows.min(axis=(2, 3))   # max와 동일 비용
            spread    = z_floor - z_min_arr        # 0=평탄, 클수록 불안정

            valid = (z_floor + dz) <= self.pallet.height
            if not valid.any():
                continue

            nv_x, nv_y = z_floor.shape
            rows = np.arange(nv_x, dtype=np.float32)[:, None]
            cols = np.arange(nv_y, dtype=np.float32)[None, :]
            dist_from_wall = (np.minimum(rows, self.nx - cx - rows)
                            + np.minimum(cols, self.ny - cy - cols))
            tiebreak = dist_from_wall * 5e-5 + (rows + cols) * 1e-5

            spread_penalty   = spread    * W_SPREAD
            flatness_penalty = np.maximum(0.0, z_floor - mean_h) * 0.15

            scores = np.where(valid,
                              z_floor + spread_penalty + flatness_penalty + tiebreak,
                              float('inf'))

            flat_idx = scores.argmin()
            ix, iy   = np.unravel_index(flat_idx, scores.shape)
            score    = float(scores[ix, iy])

            if score < best_score:
                best_score = score
                best = (float(ix * g), float(iy * g), float(z_floor[ix, iy]),
                        (dx, dy, dz), rotation)

        return best

    def _update_heightmap(
        self, x: float, y: float, z: float,
        dx: float, dy: float, dz: float,
    ) -> None:
        g = self.GRID
        ix = int(x / g)
        iy = int(y / g)
        cx = int(np.ceil(dx / g))
        cy = int(np.ceil(dy / g))
        self.heightmap[ix: min(ix + cx, self.nx),
                       iy: min(iy + cy, self.ny)] = z + dz

    def _append_placed(
        self, box: BoxInput, dims: Tuple[float, float, float],
        rotation: int, x: float, y: float, z: float,
    ) -> None:
        dx, dy, dz = dims
        self.sequence.append({
            "step":     int(box["step"]),
            "id":       int(box["id"]),
            "size":     [round(dx, 4), round(dy, 4), round(dz, 4)],
            "mass":     float(box["mass"]),
            "position": [
                round(x + dx / 2.0, 4),
                round(y + dy / 2.0, 4),
                round(z + dz / 2.0, 4),
            ],
            "rotation": int(rotation),
        })
        self._update_heightmap(x, y, z, dx, dy, dz)

    # -----------------------------------------------------------------------
    # 메인 실행
    # -----------------------------------------------------------------------

    def run(self, boxes: List[BoxInput]) -> RunResult:
        self._reset_state()

        buf = BufferManager(self.algo.buffer_size)
        buf.reset(boxes)

        while buf.has_pending():
            current = ([buf.peek_next()] if self.algo.buffer_size == 0
                       else buf.get_buffer())

            if self.should_finish(current):
                self.finished_by_user = True
                break

            best_placement = None
            best_score     = float('inf')
            best_idx       = -1

            for sel_idx, box in enumerate(current):
                found = self._find_position(box)
                if found is None:
                    continue
                _, _, z, dims, _ = found
                dx, dy, dz = dims
                score = z * 10.0 - dx * dy * dz
                if score < best_score:
                    best_score     = score
                    best_placement = found
                    best_idx       = sel_idx

            if best_placement is not None:
                x, y, z, dims, rotation = best_placement
                self._append_placed(box=current[best_idx], dims=dims,
                                    rotation=rotation, x=x, y=y, z=z)
                if self.algo.buffer_size == 0:
                    buf.pop_next()
                else:
                    buf.pop_selected(best_idx)
            else:
                self.finished = True
                if current:
                    self.terminated_step = int(current[0]["step"])
                break

        return {
            "buffer_size":      self.algo.buffer_size,
            "sequence":         self.sequence,
            "terminated":       self.finished,
            "terminated_step":  self.terminated_step,
            "finished_by_user": self.finished_by_user,
        }