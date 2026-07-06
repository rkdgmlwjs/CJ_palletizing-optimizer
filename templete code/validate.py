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


# 안정성 기준
W_SPREAD = 0.09   # 높이 편차 패널티: 피크 위 배치 회피 (0.3m 피크 → 2.7cm 불이익)
W_MASS   = 0.002  # 질량 × z 미세 tiebreak


class Palletizer:
    """
    높이맵(Heightmap) + 격자 스캔 기반 팔레타이저.

    배치 점수 (낮을수록 좋음):
      z_floor  +  mass_norm * z_floor * W_MASS  +  tiebreak

    지지율 계산 (정확한 이진 근사):
      support_ratio = (z_mean - z_min) / (z_floor - z_min)
        - z_floor : 풋프린트 내 최대 높이 (sliding_window_view.max)
        - z_min   : 풋프린트 내 최소 높이 (sliding_window_view.min)
        - z_mean  : 풋프린트 내 평균 높이 (2D 적분 이미지로 O(N) 계산)
      → 이진 분포(z_min 또는 z_floor) 가정 → 정확도 높음
      → boolean 배열 비교 없음 → 빠름

    SUPPORT_THRESHOLD 미만 위치는 배치 후보에서 제외 (하드 제약).
    안정 위치가 없으면 임시 fallback으로 유효한 위치 사용.
    """

    GRID: float = 0.005  # 5mm 해상도 (미터 단위)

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
        격자 전체 스캔으로 최적 배치 위치 탐색.

        점수 = z_floor
               + height_spread * W_SPREAD   (피크 위 배치 불이익)
               + mass_norm * z_floor * W_MASS
               + tiebreak

        height_spread = z_floor - z_min
          0       → 완전 평탄 (100% 지지) → 패널티 없음
          0.3m    → 뾰족한 피크 → 2.7cm 불이익 → 2.7cm 이내 평탄면 선호
          boolean 배열 없이 max·min 두 번으로 계산 → 빠름 (~22초)
        """
        g = self.GRID
        mass = float(box["mass"])
        mass_norm = mass / 8.0

        best = None
        best_score = float('inf')

        for (dx, dy, dz), rotation in self._candidate_orientations(box["size"]):
            cx = int(np.ceil(dx / g))
            cy = int(np.ceil(dy / g))
            if cx > self.nx or cy > self.ny:
                continue

            windows = sliding_window_view(self.heightmap, (cx, cy))
            z_floor = windows.max(axis=(2, 3))
            z_min   = windows.min(axis=(2, 3))

            # 높이 편차: 0=평탄(안정), 클수록 피크 위(불안정)
            height_spread = z_floor - z_min

            valid = (z_floor + dz) <= self.pallet.height
            if not valid.any():
                continue

            nv_x, nv_y = z_floor.shape
            rows = np.arange(nv_x, dtype=np.float32)[:, None]
            cols = np.arange(nv_y, dtype=np.float32)[None, :]
            dist_from_wall = (np.minimum(rows, self.nx - cx - rows)
                            + np.minimum(cols, self.ny - cy - cols))
            tiebreak = dist_from_wall * 5e-5 + (rows + cols) * 1e-5

            scores = np.where(
                valid,
                z_floor
                + height_spread * W_SPREAD
                + mass_norm * z_floor * W_MASS
                + tiebreak,
                float('inf')
            )

            flat_idx = scores.argmin()
            ix, iy = np.unravel_index(flat_idx, scores.shape)
            score = float(scores[ix, iy])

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

            # ── 버퍼 선택: 가장 낮은 z에 놓을 수 있는 박스 우선 ────────
            # 버퍼의 실제 효과 = 데드락 회피 (큰 박스가 막혔을 때 작은 박스 먼저)
            # "넓고 무겁고 낮은 것 먼저"는 오프라인 전체 정렬에선 유효하지만
            # 온라인 2~3개 버퍼에선 z 최소화를 방해해서 오히려 역효과
            best_placement = None
            best_score     = float('inf')
            best_idx       = -1

            for sel_idx, box in enumerate(current):
                found = self._find_position(box)
                if found is None:
                    continue
                _, _, z, dims, _ = found
                dx, dy, dz = dims
                mass = float(box["mass"])

                # z 최소화 1순위, 부피(큰 박스)·질량 미세 tiebreak
                score = z * 10.0 - dx * dy * dz - mass * 0.05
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