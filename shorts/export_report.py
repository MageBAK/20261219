import json
from pathlib import Path
from datetime import datetime, timezone


def read(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (ValueError, OSError):
        return {}


def build_all_text_results(base_dir=Path("."), output_dir=Path(".")):
    output_dir.mkdir(exist_ok=True, parents=True)
    lines = ["SHORTS | " + datetime.now(timezone.utc).isoformat()]
    outputs, events = {}, []
    for step in read(base_dir/"shorts_result.json").get("steps", {}).values():
        outputs.update(step.get("outputs") or {})
        events.extend(step.get("events") or [])
    def section(label):
        lines.extend(["", "=" * 70, label, ""])
    def show(value):
        lines.append(json.dumps(value, ensure_ascii=False, indent=2) if value else "기록 없음")
    for label, key in [("01 원본", "source_api"), ("02 사실 및 반응", "interest_analysis"),
                       ("03 시각 분석", "creative_visuals"), ("04 내레이션", "creative_story")]:
        section(label)
        show(outputs.get(key+".json") or read(base_dir/(key+".json")))
    section("04 공통 화풍 · 캐릭터 · 폴백 · 최종 프롬프트")
    prompts = read(output_dir/"z_image_prompts.json") or read(base_dir/"z_image_prompts.json") or read(base_dir/"output"/"z_image_prompts.json")
    show(prompts or [e for e in events if e.get("kind") == "sd_request"])
    for kind, label in [("encoder_result","05 NF4 인코딩"), ("sd_result","06 이미지 생성")]:
        records = [e for e in events if e.get("kind") == kind]
        section(f"{label} | 기록 {len(records)}/7")
        times, peaks = [], []
        for e in records:
            sec, peak = e.get("seconds"), e.get("peak_rss_mib")
            if isinstance(sec, (int,float)):
                times.append(sec)
            if isinstance(peak, (int,float)):
                peaks.append(peak)
            lines.append(f"{e.get('stage')} | {sec} s | RSS {peak} MiB | "
                         f"tokens {e.get('tokens','—')} | available {e.get('available_ram_mib','—')} MiB")
        if times:
            lines.append(f"추론 합계: {sum(times):.2f} s (모델 로딩 제외)")
        if peaks:
            lines.append(f"프로세스 최대 RSS: {max(peaks):.1f} MiB")
    path = output_dir/"all_text_results.txt"
    path.write_text("\n".join(lines)+"\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    print(build_all_text_results())
