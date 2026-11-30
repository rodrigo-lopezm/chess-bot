"""Typed domain dataclasses and enums for chess_bot."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class MoveClassification(str, Enum):
    """WDL-based and opening-book move classification."""

    BOOK = "Book"
    BEST = "Best"
    GREAT = "Great Move"
    EXCELLENT = "Excellent"
    GOOD = "Good"
    INACCURACY = "Inaccuracy"
    MISTAKE = "Mistake"
    BLUNDER = "Blunder"


@dataclass
class EvaluatedMove:
    """Evaluation and tactical facts for a single move in a game."""

    ply: int
    move_san: str
    move_uci: str
    fen_before: str
    fen_after: str
    score_cp: Optional[int] = None
    score_mate: Optional[int] = None
    wdl_win: Optional[float] = None
    wdl_draw: Optional[float] = None
    wdl_loss: Optional[float] = None
    eval_expectation: Optional[float] = None
    best_move_san: Optional[str] = None
    best_move_uci: Optional[str] = None
    classification: Optional[MoveClassification] = None
    clock_seconds: Optional[float] = None
    tactical_facts: List[str] = field(default_factory=list)
    pv: List[str] = field(default_factory=list)
    time_pressure: Optional[float] = None
    positional_entropy: Optional[float] = None
    time_anomaly: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ply": self.ply,
            "move_san": self.move_san,
            "move_uci": self.move_uci,
            "fen_before": self.fen_before,
            "fen_after": self.fen_after,
            "score_cp": self.score_cp,
            "score_mate": self.score_mate,
            "wdl_win": self.wdl_win,
            "wdl_draw": self.wdl_draw,
            "wdl_loss": self.wdl_loss,
            "eval_expectation": self.eval_expectation,
            "best_move_san": self.best_move_san,
            "best_move_uci": self.best_move_uci,
            "classification": self.classification.value if self.classification else None,
            "clock_seconds": self.clock_seconds,
            "tactical_facts": list(self.tactical_facts),
            "pv": list(self.pv),
            "time_pressure": self.time_pressure,
            "positional_entropy": self.positional_entropy,
            "time_anomaly": self.time_anomaly,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> EvaluatedMove:
        data = dict(data)
        if data.get("classification") is not None:
            data["classification"] = MoveClassification(data["classification"])
        return cls(**data)


@dataclass
class AnalyzedGame:
    """Full post-game analysis record."""

    game_id: str
    white: str
    black: str
    date: Optional[str] = None
    time_control: Optional[str] = None
    eco: Optional[str] = None
    opening_name: Optional[str] = None
    result: Optional[str] = None
    pgn: Optional[str] = None
    analyzed: bool = True
    moves: List[EvaluatedMove] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "game_id": self.game_id,
            "white": self.white,
            "black": self.black,
            "date": self.date,
            "time_control": self.time_control,
            "eco": self.eco,
            "opening_name": self.opening_name,
            "result": self.result,
            "pgn": self.pgn,
            "analyzed": self.analyzed,
            "moves": [m.to_dict() for m in self.moves],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> AnalyzedGame:
        data = dict(data)
        raw_moves = data.pop("moves", [])
        moves = [EvaluatedMove.from_dict(m) if isinstance(m, dict) else m for m in raw_moves]
        return cls(moves=moves, **data)
