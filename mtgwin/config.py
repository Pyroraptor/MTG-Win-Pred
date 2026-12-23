"""Column conventions for the 17Lands game-data files.

Everything the pipeline assumes about column names lives here. If your file
differs, change a default in ``ColumnMap`` (or pass your own instance) and
nothing else needs touching. Verify each assumption against your file and
record it in DATA_DICTIONARY.md.
"""

from __future__ import annotations

from dataclasses import dataclass

# Per-card column groups: <prefix><card name>, one column per card in the set.
DECK_PREFIX = "deck_"
# Opening-hand columns: forbidden in Stage 0, allowed in Stage 1 (see mtgwin/hands.py).
HAND_PREFIX = "opening_hand_"

# Stage 0 predicts from information available at deck-building time, so these
# must never reach the feature matrix. They describe what happened during the
# game, or the game's outcome.
EXCLUDED_PREFIXES = ("opening_hand_", "drawn_", "tutored_", "sideboard_")
EXCLUDED_COLUMNS = frozenset(
    {
        "won",
        "num_turns",
        "num_mulligans",
        "opp_num_mulligans",
        "opp_colors",
        "opp_rank",
        "game_time",
    }
)


@dataclass(frozen=True)
class ColumnMap:
    """Names of the non-card columns this pipeline uses."""

    draft_id: str = "draft_id"
    draft_time: str = "draft_time"
    game_number: str = "game_number"
    on_play: str = "on_play"
    won: str = "won"
    # Optional columns: used when present, skipped (with a note) when absent.
    rank: str | None = "rank"
    build_index: str | None = "build_index"
    main_colors: str | None = "main_colors"
    expansion: str | None = "expansion"
    event_type: str | None = "event_type"
    # Skill proxies: potentially leaky (may include this game and later games), so they are
    # excluded from Stage 0 unless a study explicitly opts in with allow_skill=True.
    skill_win_rate: str | None = "user_game_win_rate_bucket"
    skill_n_games: str | None = "user_n_games_bucket"

    @property
    def required(self) -> list[str]:
        return [self.draft_id, self.draft_time, self.game_number, self.on_play, self.won]

    @property
    def optional(self) -> list[str]:
        return [
            c
            for c in (
                self.rank,
                self.build_index,
                self.main_colors,
                self.expansion,
                self.event_type,
                self.skill_win_rate,
                self.skill_n_games,
            )
            if c is not None
        ]

    @property
    def allowed_context_sources(self) -> frozenset[str]:
        """Non-card columns allowed to feed the Stage 0 feature matrix."""
        allowed = {self.game_number, self.on_play}
        if self.rank is not None:
            allowed.add(self.rank)
        return frozenset(allowed)

    @property
    def skill_sources(self) -> frozenset[str]:
        """Skill-proxy columns: allowed only with allow_skill=True."""
        return frozenset(c for c in (self.skill_win_rate, self.skill_n_games) if c is not None)


# Static card properties from an attribute table (e.g. Scryfall). They describe the card, not any game, so they
# are known at deck-building time. Only these columns may be aggregated into deck features; anything else
# (prices, play statistics, win rates) is refused.
ATTRIBUTE_COLUMNS = frozenset(
    {"card", "scryfall_name", "mana_value", "type_line", "colors", "color_identity", "rarity",
     "power", "toughness", "keywords", "layout"}
)
