import io
import json
import queue
import struct
import unittest

from nonstream.serve import Dropped, read_frames


def frame(kind, payload=b""):
    return kind + struct.pack("<I", len(payload)) + payload


def start(ident, *words):
    return frame(b"S", json.dumps({"id": ident, "hotwords": list(words)}).encode())


class ServeFrames(unittest.TestCase):
    def test_utterances_end_drop_and_lose_their_parent(self):
        jobs = queue.Queue()
        requests = (start(1, "\u5f20\u73ca") + frame(b"A", b"\1\0" * 4) + frame(b"A", b"\2\0") + frame(b"E") +
                    start(2) + frame(b"A", b"\3\0") + frame(b"C") +
                    start(3) + frame(b"A", b"\4\0"))
        read_frames(io.BytesIO(requests), jobs)

        first = jobs.get_nowait()
        self.assertEqual((first.ident, first.hotwords), (1, ["\u5f20\u73ca"]))
        audio = b""
        while part := first.read(6):
            audio += part
        self.assertEqual(audio, b"\1\0" * 4 + b"\2\0")
        self.assertEqual(first.read(6), b"")

        for ident in (2, 3):
            dropped = jobs.get_nowait()
            self.assertEqual(dropped.ident, ident)
            with self.assertRaises(Dropped):
                dropped.read(2)
        self.assertIsNone(jobs.get_nowait())

    def test_a_new_utterance_drops_an_unfinished_one(self):
        jobs = queue.Queue()
        read_frames(io.BytesIO(start(1) + frame(b"A", b"\1\0") + start(2) + frame(b"E")), jobs)
        with self.assertRaises(Dropped):
            jobs.get_nowait().read(2)
        self.assertEqual(jobs.get_nowait().read(2), b"")


if __name__ == "__main__":
    unittest.main()
