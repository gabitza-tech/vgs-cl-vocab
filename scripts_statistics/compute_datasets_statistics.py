import json
import sys
from tqdm import tqdm
import soundfile as sf


def main():
    if len(sys.argv) != 2:
        print("Usage:")
        print("  python stats.py data.jsonl")
        sys.exit(1)

    json_path = sys.argv[1]

    total_duration = 0.0
    total_words = 0
    total_tags = 0
    total_samples = 0

    total_fa_conf = 0.0
    total_fa_count = 0

    failed_audio = 0

    with open(json_path, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Processing"):
            line = line.strip()
            if not line:
                continue

            try:
                sample = json.loads(line)
            except json.JSONDecodeError:
                continue

            total_samples += 1

            # ================================
            # 1. AUDIO DURATION
            # ================================
            audio_path = sample.get("audio_filepath")
            if audio_path:
                try:
                    info = sf.info(audio_path)
                    duration = info.frames / info.samplerate
                    total_duration += duration
                except Exception:
                    failed_audio += 1

            # ================================
            # 2. WORD COUNT FROM TEXT
            # ================================
            text = sample.get("text", "")
            total_words += len(text.strip().split())

            # ================================
            # 3. TAG COUNT
            # ================================
            tags = sample.get("tag2text+blip2+coco", [])
            total_tags += len(tags)

            # ================================
            # 4. FORCED ALIGNMENT CONFIDENCE
            # ================================
            fa = sample.get("forced_alignments", [])
            for entry in fa:
                if len(entry) >= 4:
                    total_fa_conf += float(entry[3])
                    total_fa_count += 1

    # ================================
    # FINAL STATISTICS
    # ================================
    valid_audio = max(1, total_samples - failed_audio)

    avg_duration = total_duration / valid_audio
    avg_words = total_words / max(1, total_samples)
    avg_tags = total_tags / max(1, total_samples)
    avg_fa_conf = total_fa_conf / max(1, total_fa_count)

    print("\n========== DATASET STATISTICS ==========")
    print(f"Total samples                     : {total_samples}")
    print(f"Average utterance duration (sec) : {avg_duration:.3f}")
    print(f"Average words per text           : {avg_words:.2f}")
    print(f"Average tags per sample          : {avg_tags:.2f}")
    print(f"Average forced alignment score   : {avg_fa_conf:.4f}")
    print("=======================================\n")


if __name__ == "__main__":
    main()
