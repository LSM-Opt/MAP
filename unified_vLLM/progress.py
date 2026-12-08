"""Per-request record of P/D stages. The inference body and KV data are not stored."""

import time


class RequestProgress:
    def __init__(self, active_ttl=660, completed_ttl=60, capacity=256):
        self.active_ttl = active_ttl
        self.completed_ttl = completed_ttl
        self.capacity = capacity
        self.requests = {}

    def _prune(self):
        now = time.monotonic()
        self.requests = {key: value for key, value in self.requests.items()
                         if value["expires"] > now}

    def start(self, request_id):
        self._prune()
        if request_id in self.requests:
            raise ValueError("이미 사용 중인 진행 조회 요청 ID입니다.")
        if len(self.requests) >= self.capacity:
            raise OverflowError("진행 조회 요청이 많습니다. 잠시 후 다시 시도하세요.")
        self.requests[request_id] = {
            "events": [], "done": False, "expires": time.monotonic() + self.active_ttl,
        }

    def add(self, request_id, event, **details):
        record = self.requests.get(request_id)
        if record is not None:
            record["events"].append({"event": event, **details})

    def finish(self, request_id):
        record = self.requests.get(request_id)
        if record is not None:
            record["done"] = True
            record["expires"] = time.monotonic() + self.completed_ttl

    def get(self, request_id):
        self._prune()
        record = self.requests.get(request_id)
        if record is None:
            return None
        return {"request_id": request_id, "events": list(record["events"]), "done": record["done"]}
