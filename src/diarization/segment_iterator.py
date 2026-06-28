from collections import defaultdict


class SegmentIterator:

    def __init__(self, rttm_path):

        self.rttm_path = rttm_path

    # ==================================================
    # Read RTTM
    # ==================================================

    def segments(self):

        with open(self.rttm_path) as f:

            for line in f:

                if not line.startswith("SPEAKER"):
                    continue

                parts = line.strip().split()

                start = float(parts[3])

                duration = float(parts[4])

                yield {

                    "speaker": parts[7],

                    "start": start,

                    "end": start + duration,

                    "duration": duration

                }

    # ==================================================
    # Group by speaker
    # ==================================================

    def by_speaker(self):

        speakers = defaultdict(list)

        for segment in self.segments():

            speakers[
                segment["speaker"]
            ].append(segment)

        return speakers

    # ==================================================
    # Statistics
    # ==================================================

    def stats(self):

        speakers = self.by_speaker()

        stats = {}

        for speaker, segments in speakers.items():

            total = sum(

                s["duration"]

                for s in segments

            )

            stats[speaker] = {

                "segments": len(segments),

                "total_duration": total

            }

        return stats