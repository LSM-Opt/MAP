"""Stateful policy that selects from a list of ready candidates."""


class RoundRobinSelector:
    def __init__(self):
        self.cursor = 0

    def select(self, candidates):
        if not candidates:
            raise ValueError("선택 가능한 엔진이 없습니다.")
        selected = candidates[self.cursor % len(candidates)]
        self.cursor += 1
        return selected
