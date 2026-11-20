"""Persistent, observation-only descriptive evidence for the Silent Listener.

Everything here is computed from the SAME public snapshots given to the LLM.
No simulator objects, hidden parameters, implementation details or ground truth
are accessed. These are descriptive correlations, NOT verified causal laws.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from math import atan2, cos, degrees, hypot, sin
from typing import Any


def _round_mean(total: float, count: int) -> float | None:
    return round(total / count, 4) if count else None


def _shortest_difference(new: float, old: float, size: float) -> float:
    return (new - old + size / 2) % size - size / 2


def _turn_degrees(old_direction: list[float], new_direction: list[float]) -> float:
    old_angle = atan2(old_direction[1], old_direction[0])
    new_angle = atan2(new_direction[1], new_direction[0])
    difference = new_angle - old_angle
    return abs(degrees(atan2(sin(difference), cos(difference))))


class EvidenceLedger:
    """Running statistics with a fixed-size prompt view and full on-disk view.

    Repeated observations may be temporally correlated. Neither the counts nor
    group means are statistical tests, independent samples, or ground truth.
    """

    def __init__(self, prompt_max_groups: int = 12):
        if prompt_max_groups < 1:
            raise ValueError('prompt_max_groups must be at least 1')
        self.prompt_max_groups = prompt_max_groups
        self.snapshots_observed = 0
        self.transitions_observed = 0
        self.agent_states_observed = 0
        self.agent_transitions_observed = 0
        self.last_step: int | None = None
        self.metric_sums: dict[str, float] = {}
        self.metric_counts: Counter[str] = Counter()
        self.color_by_neighbor_count: dict[int, Counter[str]] = defaultdict(Counter)
        self.turn_sum = 0.0
        self.displacement_sum = 0.0
        self.neighbor_change_sum = 0.0
        self.turn_by_previous_neighbor_count: dict[int, dict[str, float]] = defaultdict(
            lambda: {'count': 0, 'turn_sum': 0.0, 'neighbor_change_sum': 0.0}
        )
        self.color_transitions: Counter[str] = Counter()
        self.last_transition: dict[str, Any] | None = None

    @staticmethod
    def _validated_agents(snapshot: dict) -> dict:
        agents = snapshot['agents']
        if len(agents) != snapshot['agent_count']:
            raise ValueError('Evidence snapshot is missing agents')
        by_id = {agent['id']: agent for agent in agents}
        if len(by_id) != len(agents):
            raise ValueError('Evidence snapshot has duplicate agent IDs')
        for agent in agents:
            if agent['neighbor_count'] != len(agent['neighbors']):
                raise ValueError('Evidence snapshot neighbor count is inconsistent')
        return by_id

    def update(self, snapshot: dict, previous_snapshot: dict | None) -> None:
        step = snapshot['step']
        if self.last_step is not None and step != self.last_step + 1:
            raise ValueError('Evidence ledger requires consecutive steps')
        if previous_snapshot is not None and previous_snapshot['step'] != step - 1:
            raise ValueError('Evidence transition is not between consecutive steps')
        if self.last_step is not None and previous_snapshot is None:
            raise ValueError('Missing previous snapshot for evidence transition')
        if self.last_step is None and previous_snapshot is not None:
            raise ValueError('First evidence observation must be initial snapshot')

        current_agents = self._validated_agents(snapshot)
        old_agents = self._validated_agents(previous_snapshot) if previous_snapshot is not None else {}
        if previous_snapshot is not None:
            if set(old_agents) != set(current_agents):
                raise ValueError('Agent IDs changed; refusing incomplete evidence comparison')
            if previous_snapshot['world'] != snapshot['world']:
                raise ValueError('World geometry changed; cannot compare toroidal motion')

        # Read only the observable public metrics already in the snapshot.
        for metric, value in snapshot.get('system_metrics', {}).items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                self.metric_sums[metric] = self.metric_sums.get(metric, 0.0) + float(value)
                self.metric_counts[metric] += 1
        for agent in current_agents.values():
            self.color_by_neighbor_count[int(agent['neighbor_count'])][str(agent['color'])] += 1
        self.snapshots_observed += 1
        self.agent_states_observed += len(current_agents)
        self.last_step = step

        if previous_snapshot is None:
            self.last_transition = None
            return

        width = float(snapshot['world']['width'])
        height = float(snapshot['world']['height'])
        if width <= 0 or height <= 0:
            raise ValueError('Invalid world dimensions')
        local_turn = 0.0
        local_displacement = 0.0
        local_neighbor_change = 0.0
        local_color_changes = 0
        for agent_id, current in current_agents.items():
            old = old_agents[agent_id]
            turn = _turn_degrees(old['direction'], current['direction'])
            dx = _shortest_difference(current['position'][0], old['position'][0], width)
            dy = _shortest_difference(current['position'][1], old['position'][1], height)
            displacement = hypot(dx, dy)
            neighbor_change = abs(current['neighbor_count'] - old['neighbor_count'])
            local_turn += turn
            local_displacement += displacement
            local_neighbor_change += neighbor_change
            group = self.turn_by_previous_neighbor_count[int(old['neighbor_count'])]
            group['count'] += 1
            group['turn_sum'] += turn
            group['neighbor_change_sum'] += neighbor_change
            old_color, new_color = str(old['color']), str(current['color'])
            self.color_transitions[f'{old_color}->{new_color}'] += 1
            if old_color != new_color:
                local_color_changes += 1

        n = len(current_agents)
        self.transitions_observed += 1
        self.agent_transitions_observed += n
        self.turn_sum += local_turn
        self.displacement_sum += local_displacement
        self.neighbor_change_sum += local_neighbor_change
        self.last_transition = {
            'from_step': previous_snapshot['step'], 'to_step': step,
            'agent_count': n,
            'mean_abs_turn_degrees': _round_mean(local_turn, n),
            'mean_displacement': _round_mean(local_displacement, n),
            'mean_abs_neighbor_count_change': _round_mean(local_neighbor_change, n),
            'color_changes': local_color_changes,
        }

    def _views(self, *, for_prompt: bool) -> dict:
        colors = sorted({color for counts in self.color_by_neighbor_count.values()
                         for color in counts})
        groups = sorted(self.color_by_neighbor_count)
        turn_groups = sorted(self.turn_by_previous_neighbor_count)
        selected_groups = groups
        selected_turn_groups = turn_groups
        if for_prompt:
            # The FULL cumulative table stays in evidence_current.json. Only
            # the derived SUMMARY sent to the LLM is bounded, not the snapshots.
            selected_groups = sorted(groups, key=lambda count: (-sum(
                self.color_by_neighbor_count[count].values()), count))[:self.prompt_max_groups]
            selected_turn_groups = sorted(turn_groups, key=lambda count: (-self.turn_by_previous_neighbor_count[count]['count'], count))[:self.prompt_max_groups]
            selected_groups.sort()
            selected_turn_groups.sort()
        result = {
            'descriptive_only': True,
            'coverage': {
                'snapshots': self.snapshots_observed,
                'transitions': self.transitions_observed,
                'agent_states': self.agent_states_observed,
                'agent_transitions': self.agent_transitions_observed,
            },
            'mean_system_metrics': {
                k: _round_mean(self.metric_sums[k], self.metric_counts[k])
                for k in sorted(self.metric_sums)
            },
            'mean_transition_metrics': {
                'abs_turn_degrees': _round_mean(self.turn_sum, self.agent_transitions_observed),
                'toroidal_displacement': _round_mean(self.displacement_sum, self.agent_transitions_observed),
                'abs_neighbor_count_change': _round_mean(self.neighbor_change_sum, self.agent_transitions_observed),
            },
            'color_columns': colors,
            'observed_neighbor_count_color_rows': [
                [n, *[self.color_by_neighbor_count[n][color] for color in colors]]
                for n in selected_groups
            ],
            'previous_neighbor_count_turn_rows': [
                [n, int(self.turn_by_previous_neighbor_count[n]['count']),
                 _round_mean(self.turn_by_previous_neighbor_count[n]['turn_sum'],
                             int(self.turn_by_previous_neighbor_count[n]['count']))]
                for n in selected_turn_groups
            ],
            'color_transitions': dict(sorted(self.color_transitions.items())),
            'last_transition': self.last_transition,
        }
        if for_prompt:
            result['summary_groups_omitted'] = {
                'color': len(groups) - len(selected_groups),
                'turn': len(turn_groups) - len(selected_turn_groups),
            }
        return result

    def to_prompt_dict(self) -> dict:
        """Small cumulative descriptive summary; never substitutes full snapshots."""
        return self._views(for_prompt=True)

    def to_disk_dict(self) -> dict:
        """Complete accumulated evidence groups, without top-k prompt bounding."""
        return self._views(for_prompt=False)
