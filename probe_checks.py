import json
from unittest.mock import patch

from probe import investigate, step
from workspace import workspace


def main():
    with workspace({"values": "z\na\nz\n", "path": "values\n"}) as root:
        state = dict(trace=[], answer=None)
        assert "Inspect" in step(root, state, "ANSWER cat values")
        assert "complete" in step(root, state, "LOOK cat values\ncat path")
        assert not state["trace"]
        assert json.loads(step(root, state, "LOOK cat path"))["stdout"] == "values\n"
        assert "blocked" in step(root, state, "LOOK cat path")
        assert len(state["trace"]) == 1
        for attempt in ("ANSWER echo 2 > values", "ANSWER cat no-such | wc -l"):
            assert json.loads(step(root, state, attempt))["exit"] != "0"
            assert state["answer"] is None
        assert json.loads(step(root, state, "ANSWER true"))["exit"] == "empty"
        assert (root / "values").read_text() == "z\na\nz\n"
        assert json.loads(step(root, state, "ANSWER wc -l < values", "grep -qx 2"))["exit"] == "rejected"
        assert state["answer"] is None
        assert step(root, state, "ANSWER sort -u values | wc -l", "grep -qx 2") is None
        assert state["answer"] == "2\n"

        # Shell syntax in an observed filename must stay literal.
        path = "team $(echo item) 'notes'.lst"
        (root / path).write_text("blue\n")
        state = dict(trace=[], answer=None, bound=True)
        step(root, state, "LOOK find . -name '*.lst' -type f")
        assert state["files"] == {"F1": "./" + path}
        assert json.loads(step(root, state, 'LOOK cat "$F2"'))["exit"] != "0"
        assert step(root, state, 'ANSWER cat "$F1"') is None
        assert state["answer"] == "blue\n"

        # Only the still-unsolved trajectory should receive the verifier rejection.
        draws = iter(
            [
                ["LOOK cat path", "LOOK ls"],
                ["ANSWER wc -l < values", "ANSWER tail -n 1 values"],
                ["ANSWER sort -u values | wc -l"],
            ]
        )

        def sample(model, tok, histories, *args, **kwargs):
            reply = next(draws)
            assert len(histories) == len(reply)
            if len(reply) == 1:
                assert "rejected" in histories[0][-1][1]
                assert "values" in histories[0][3][1]
            return reply

        with patch("probe.batch_reply", side_effect=sample):
            rows = investigate(
                None, None, [root, root], ["Count unique", "Last line"], checks=["grep -qx 2", None]
            )
            assert [r["answer"] for r in rows] == ["2\n", "z\n"]
        bad = "ANSWER wc -l < values"
        with patch(
            "probe.batch_reply",
            side_effect=[
                ["LOOK cat path"],
                [bad],
                [bad],
                [bad, "ANSWER sort -u values | wc -l", bad, bad],
            ],
        ):
            (row,) = investigate(None, None, [root], ["Count unique"], checks=["grep -qx 2"])
            assert row["answer"] == "2\n" and len(row["trace"]) == 3
        with patch("probe.batch_reply", return_value=["LOOK cat path"]):
            (row,) = investigate(None, None, [root], ["Test"], turns=2)
            assert len(row["trace"]) == 1 and row["answer"] is None
            assert row["reason"] == "Turn limit reached."
    print(
        "Passed read-only execution, failed pipelines, verification, repeat blocking, batching and turn limits."
    )


if __name__ == "__main__":
    main()
