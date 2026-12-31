"""ChatML turn framing and incremental delegation parsing (inclusionAI, Apache-2.0)."""

import re
from datetime import datetime
from zoneinfo import ZoneInfo

DIALECTS = {
    "四川话": "西南官话",
    "粤语": "粤语",
    "上海话": "吴语",
    "湖南话": "长沙话",
    "山东话": "胶辽官话",
    "东北话": "东北官话",
    "陕西话": "中原官话",
    "河北话": "冀鲁官话",
    "安徽话": "江淮官话",
    "闽南语": "闽南语",
}
EMOTIONS = {
    s: s
    for s in ("喜悦", "悲伤", "生气", "愤怒", "懊悔", "安慰", "委屈", "撒娇", "恐惧")
}
STYLES = {
    "语速快": "语速非常快",
    "语速慢": "语速非常慢",
    "语调高": "语调高",
    "语调低": "语调低",
    "音量大": "音量大",
    "音量小": "音量小",
}


def select_instruct(attributes):
    for group in (DIALECTS, EMOTIONS, STYLES):
        for name in attributes:
            if name in group:
                return group[name]
    return ""


def session_prompt(prompt, config):
    text = (prompt or "").strip() or config["system_prompt"]
    text = config.get("additional_system_prompts", {}).get(text, text)
    text = re.sub(
        r"\n\n当前日期（北京时间）：\d+年\d+月\d+日，星期[一二三四五六日]。$", "", text
    )
    day = datetime.now(ZoneInfo("Asia/Shanghai")).date()
    weekday = "一二三四五六日"[day.weekday()]
    return f"{text}\n\n当前日期（北京时间）：{day.year}年{day.month}月{day.day}日，星期{weekday}。"


class DuplexProtocol:
    """Only ordinary tokens outside a task can become audible speech."""

    def __init__(self, tokenizer, config):
        self.tokenizer = tokenizer
        self.special = {
            i
            for i, token in tokenizer.get_added_tokens_decoder().items()
            if token.special
        }

        def special(token):
            i = tokenizer.token_to_id(token)
            if i not in self.special:
                raise ValueError(f"Missing special token {token}")
            return i

        spec = config["duplex"]["protocol"]
        self.states = {
            special(f"<{name}>"): name
            for name in ("response", "listen", "backchannel", "silence")
        }
        self.turn = special("<|turn_eos|>")
        self.end = special("<|im_end|>")
        self.open = special("<delegation>")
        self.close = special("</delegation>")
        self.pad = special("<|audio_pad|>")
        if (
            spec["ids"]
            != {
                **{name: i for i, name in self.states.items()},
                "turn_eos": self.turn,
                "im_end": self.end,
            }
            or self.pad != config["audio_token_id"]
            or spec["chunk_ms"] != 400
            or spec["max_text_tokens"] != 5
        ):
            raise ValueError("Incompatible duplex tokenizer or protocol")
        self.attrs = {
            tokenizer.token_to_id(f"<|{name}|>"): name
            for name in [*DIALECTS, *EMOTIONS, *STYLES]
        }
        start = special("<|im_start|>")
        audio_start, audio_end = special("<|audio_start|>"), special("<|audio_end|>")
        self.boundaries = {start, self.end, audio_start, self.pad, audio_end}
        self.newline = self.encode("\n")
        self.system = [start] + self.encode("system\n")
        self.user = [start] + self.encode("user\n") + [audio_start]
        self.audio = [self.pad] * 5 + [audio_end]
        self.assistant = (
            [self.end] + self.newline + [start] + self.encode("assistant\n")
        )
        self.active = False
        self._clear_task()

    def _clear_task(self):
        self.depth = 0
        self.invalid = False
        self.pending = []

    def encode(self, text):
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        if self.boundaries.intersection(ids):
            raise ValueError("Message cannot contain ChatML or audio boundaries")
        return ids

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=False)

    def system_ids(self, text):
        return self.system + self.encode(text) + [self.end] + self.newline

    def chunk_ids(self, first, prefix=""):
        head = self.user if first else self.newline + self.user
        feedback = self.encode("\n" + prefix) if prefix else []
        return head + self.audio + feedback + self.assistant, len(head)

    def parse(self, ids):
        state = self.states.get(ids[0], "invalid") if ids else "invalid"
        turn = self.turn in ids
        errors, body, attrs, goals = [], [], [], []
        if state == "listen":
            self.active = False
            self._clear_task()
        if state == "invalid":
            errors.append("invalid_first_state")
        chunk_end = bool(ids and ids[-1] == self.end)
        if not chunk_end:
            errors.append("missing_im_end")
        if turn and (ids[-2:] != [self.turn, self.end] or ids.count(self.turn) != 1):
            errors.append("invalid_turn_end")
        start = 0 if state == "invalid" else 1
        for token in ids[start : -1 if chunk_end else None]:
            if token == self.open:
                if self.depth:
                    self.invalid = True
                    errors.append("nested_delegation")
                self.depth += 1
            elif token == self.close:
                if not self.depth:
                    errors.append("unexpected_delegation_close")
                    continue
                self.depth -= 1
                if not self.depth:
                    goal = self.decode(self.pending).strip()
                    if not goal:
                        errors.append("empty_delegation")
                    elif not self.invalid:
                        goals.append({"content": goal})
                    self._clear_task()
            elif token == self.turn:
                if self.depth:
                    errors.append("unclosed_delegation")
                    self._clear_task()
            elif self.depth:
                if token in self.special:
                    errors.append("protocol_token_in_delegation")
                    self.invalid = True
                else:
                    self.pending.append(token)
            elif token in self.attrs:
                name = self.attrs[token]
                if self.active or body or name in attrs:
                    errors.append("invalid_attribute")
                attrs.append(name)
            elif token in self.special:
                errors.append("extra_protocol_token")
            else:
                body.append(token)
        if len(body) > 5:
            errors.append("too_many_text_tokens")
        if state in ("listen", "silence") and (
            body or attrs or turn or goals or self.open in ids
        ):
            errors.append("quiet_state_payload")
        if errors:
            if self.depth:
                self.invalid = True
            body, attrs, goals = [], [], []
        self.active = bool((self.active or body) and not turn)
        return {
            "state": state,
            "turn_eos": turn,
            "chunk_eos": chunk_end,
            "token_ids": ids,
            "raw": self.decode(ids),
            "text": self.decode(body),
            "text_token_ids": body,
            "attributes": attrs,
            "protocol_errors": errors,
            "delegation_started": self.open in ids,
            "delegations": goals,
        }
