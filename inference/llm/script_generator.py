"""Self-hosted Qwen2.5-1.5B-Instruct script, storyboard, and shorts generator.

Runs sequentially (and unloads cleanly) so GPU VRAM is free for video/image
models. Also supports CPU inference if GPU is reserved or unavailable.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from inference.video.ltx_pipeline import free_gpu_memory

REQUIRED_SCENE_KEYS = {
    "scene_id",
    "timestamp",
    "narration_segment",
    "visual_prompt",
    "visual_type",
    "requires_video_gen",
    "requires_image_gen",
    "duration",
    "aspect_ratio",
    "subtitle_text",
    "transition",
    "asset_filename",
}


class ScriptGenerator:
    """Generates long-form script, structured storyboard, and 3 short-form scripts."""

    def __init__(
        self,
        repo_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
        cache_dir: Optional[str] = None,
        device: str = "auto",
    ) -> None:
        self.repo_id = repo_id
        self.cache_dir = cache_dir or os.environ.get("HF_HOME", "/tmp/hf_cache")
        self.device = device
        self._model = None
        self._tokenizer = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        use_cuda = torch.cuda.is_available() and self.device != "cpu"
        dtype = torch.float16 if use_cuda else torch.float32
        print(f"[LLM] Loading {self.repo_id} (cuda={use_cuda}, dtype={dtype})...")
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.repo_id, cache_dir=self.cache_dir
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            self.repo_id,
            torch_dtype=dtype,
            device_map="auto" if use_cuda else None,
            cache_dir=self.cache_dir,
        )
        if not use_cuda:
            self._model.to("cpu")
        print(f"[LLM] Loaded {self.repo_id} on device={self._model.device}")

    def _chat(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 2048) -> str:
        import torch

        self._load()
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        text = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._tokenizer([text], return_tensors="pt").to(self._model.device)
        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
            )
        gen_ids = outputs[0][inputs.input_ids.shape[1] :]
        return self._tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    @staticmethod
    def _extract_json(raw: str) -> Any:
        cleaned = raw.strip()
        fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
        if fence_match:
            cleaned = fence_match.group(1).strip()

        # Remove trailing commas before } or ] that small LLMs occasionally emit
        cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)
        decoder = json.JSONDecoder()
        for idx, ch in enumerate(cleaned):
            if ch in "{[":
                try:
                    obj, _ = decoder.raw_decode(cleaned, idx)
                    return obj
                except json.JSONDecodeError:
                    continue
        raise ValueError(f"No valid JSON object or array found in LLM output: {raw[:300]!r}")

    def _chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int = 1536,
        retries: int = 3,
        expected_type: Optional[type] = None,
    ) -> Any:
        last_err: Optional[Exception] = None
        prompt = user_prompt
        for attempt in range(1, retries + 1):
            raw = self._chat(system_prompt, prompt, max_new_tokens=max_new_tokens)
            try:
                parsed = self._extract_json(raw)
                if expected_type is dict and isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], dict):
                    parsed = parsed[0]
                if expected_type is dict and isinstance(parsed, list) and parsed and all(isinstance(x, str) for x in parsed):
                    raise ValueError("Got JSON array of strings instead of JSON object")
                if expected_type is list and isinstance(parsed, dict) and isinstance(parsed.get("scenes"), list):
                    parsed = parsed["scenes"]
                if expected_type is not None and not isinstance(parsed, expected_type):
                    raise ValueError(f"Expected {expected_type.__name__}, got {type(parsed).__name__}")
                return parsed
            except Exception as exc:
                last_err = exc
                print(f"[LLM] JSON parse failed (attempt {attempt}/{retries}): {exc}")
                type_hint = "JSON object {...}" if expected_type is dict else "JSON array [...]" if expected_type is list else "valid RFC-8259 JSON"
                prompt = (
                    f"{user_prompt}\n\n"
                    f"CRITICAL: Output ONLY a {type_hint}. No markdown fences, no comments, no trailing commas."
                )
        raise RuntimeError(f"Qwen2.5-1.5B failed to produce valid JSON after {retries} attempts: {last_err}")

    @staticmethod
    def normalize_storyboard(
        scenes: List[Dict[str, Any]],
        max_video_clips: int = 6,
    ) -> List[Dict[str, Any]]:
        """Validate and normalize scene dicts to match Stage 3 schema."""
        normalized: List[Dict[str, Any]] = []
        current_sec = 0.0
        video_count = 0

        for idx, scene in enumerate(scenes, start=1):
            dur = float(scene.get("duration", 10.0))
            mins, secs = divmod(int(current_sec), 60)
            ts = scene.get("timestamp") or f"{mins:02d}:{secs:02d}"

            req_video = bool(scene.get("requires_video_gen", False))
            if req_video and video_count >= max_video_clips:
                req_video = False
            if req_video:
                video_count += 1

            req_image = not req_video
            ext = "mp4" if req_video else "png"
            scene_id = str(scene.get("scene_id") or f"scene_{idx:03d}")
            narration = str(scene.get("narration_segment", "")).strip()

            normalized.append(
                {
                    "scene_id": scene_id,
                    "timestamp": ts,
                    "narration_segment": narration,
                    "visual_prompt": str(scene.get("visual_prompt", narration[:120])).strip(),
                    "visual_type": "video_clip" if req_video else str(scene.get("visual_type", "ai_image")),
                    "requires_video_gen": req_video,
                    "requires_image_gen": req_image,
                    "duration": dur,
                    "aspect_ratio": str(scene.get("aspect_ratio", "16:9")),
                    "subtitle_text": str(scene.get("subtitle_text", narration)).strip(),
                    "transition": str(scene.get("transition", "crossfade")),
                    "asset_filename": str(scene.get("asset_filename") or f"{scene_id}.{ext}"),
                }
            )
            current_sec += dur

        return normalized

    def generate_production_package(
        self,
        topic: str,
        audience: str = "curious general audience",
        tone: str = "engaging, clear, documentary",
        style: str = "cinematic, clean editorial visuals",
        target_duration_sec: int = 600,
        num_shorts: int = 3,
        max_video_clips: int = 6,
        num_scenes: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Generate full script, storyboard, metadata, and short-form scripts via Qwen2.5-1.5B."""
        if num_scenes is None:
            if target_duration_sec >= 540:
                scene_count = max(40, min(60, round(target_duration_sec / 11.0)))
            else:
                scene_count = max(5, round(target_duration_sec / 13.5))
        else:
            scene_count = num_scenes

        scene_dur = round(target_duration_sec / float(scene_count), 2)
        words_per_scene = max(28, min(45, round(scene_dur * 2.8)))

        system_prompt = (
            "You are a senior documentary scriptwriter and video producer. "
            "Always respond with valid JSON only, no markdown commentary."
        )

        # Step 1: Metadata, outline beats, and shorts
        outline_prompt = (
            f"Create a documentary video plan for topic: '{topic}'.\n"
            f"Audience: {audience}. Tone: {tone}. Visual style: {style}.\n"
            f"Return a JSON object with:\n"
            f"- title (string)\n"
            f"- description (string, 2-3 sentences)\n"
            f"- hashtags (array of 5 strings)\n"
            f"- visual_continuity (object with style_prefix and palette)\n"
            f"- section_topics (array of {scene_count} distinct, sequential scene subtopics covering intro, mechanism, examples, and conclusion)\n"
            f"- shorts (array of {num_shorts} objects, each with: short_id ('short_1'..), title, hook, "
            f"narration_text (80-100 words), source_scene_ids (array of scene_001..), hashtags (array))."
        )
        outline = self._chat_json(system_prompt, outline_prompt, max_new_tokens=2048, expected_type=dict)
        if not isinstance(outline, dict):
            raise RuntimeError(f"Expected JSON object for outline, got {type(outline).__name__}")

        beats = [str(b).strip() for b in outline.get("section_topics", []) if str(b).strip()]
        while len(beats) < scene_count:
            missing = scene_count - len(beats)
            ext_prompt = (
                f"For documentary '{topic}', we already have {len(beats)} scene topics ending with: "
                f"{beats[-3:]}. Generate {missing} MORE distinct sequential scene subtopics as a JSON array of strings."
            )
            extra = self._chat_json(system_prompt, ext_prompt, max_new_tokens=1024, expected_type=list)
            if not isinstance(extra, list) or not extra:
                raise RuntimeError(f"Failed to extend outline beats to {scene_count} scenes.")
            beats.extend(str(b).strip() for b in extra if str(b).strip())
        beats = beats[:scene_count]

        # Step 2: Generate scenes in small batches so 1.5B never truncates JSON
        raw_scenes: List[Dict[str, Any]] = []
        batch_size = 5
        hero_indices = set(
            round(i * (scene_count - 1) / max(1, max_video_clips - 1))
            for i in range(min(max_video_clips, scene_count))
        )
        for start in range(0, scene_count, batch_size):
            end = min(start + batch_size, scene_count)
            batch_beats = beats[start:end]
            beat_lines = "\n".join(
                f"- scene_{start + idx + 1:03d} (requires_video_gen={'true' if (start + idx) in hero_indices else 'false'}): {b}"
                for idx, b in enumerate(batch_beats)
            )
            batch_prompt = (
                f"Documentary title: '{outline.get('title', topic)}' (style: {style}).\n"
                f"Write scenes {start + 1} to {end} of {scene_count} for these beats:\n{beat_lines}\n\n"
                f"Return a JSON array of exactly {len(batch_beats)} objects, each with:\n"
                f"- scene_id (string, e.g. 'scene_{start + 1:03d}')\n"
                f"- narration_segment (string, 2-3 full sentences totaling {words_per_scene}-{words_per_scene + 12} words of engaging spoken narration, no stage directions)\n"
                f"- visual_prompt (string, detailed concrete visual scene description, no text overlays)\n"
                f"- requires_video_gen (boolean, matching the hint above)\n"
                f"- requires_image_gen (boolean, opposite of requires_video_gen)\n"
                f"- duration (number, {scene_dur})\n"
                f"- transition ('crossfade')"
            )
            batch_data = self._chat_json(system_prompt, batch_prompt, max_new_tokens=1536, expected_type=list)
            if isinstance(batch_data, dict) and "scenes" in batch_data:
                batch_data = batch_data["scenes"]
            if not isinstance(batch_data, list) or len(batch_data) < len(batch_beats):
                raise RuntimeError(
                    f"Batch {start + 1}-{end} returned {len(batch_data) if isinstance(batch_data, list) else type(batch_data).__name__}, "
                    f"expected {len(batch_beats)} scenes."
                )
            for idx, item in enumerate(batch_data[: len(batch_beats)]):
                item["scene_id"] = f"scene_{start + idx + 1:03d}"
                item["duration"] = float(item.get("duration") or scene_dur)
                raw_scenes.append(item)

        scenes = self.normalize_storyboard(raw_scenes, max_video_clips=max_video_clips)
        if len(scenes) != scene_count:
            raise RuntimeError(f"Expected {scene_count} scenes after normalization, got {len(scenes)}")

        for s in scenes:
            if len(s["narration_segment"].split()) < 6 or not s["visual_prompt"]:
                raise RuntimeError(f"Scene {s['scene_id']} has empty/insufficient LLM content: {s}")

        full_narration = "\n\n".join(s["narration_segment"] for s in scenes)
        total_words = len(full_narration.split())
        if num_scenes is None and target_duration_sec >= 540:
            if not (40 <= len(scenes) <= 60):
                raise RuntimeError(f"10-minute production requires 40-60 scenes, got {len(scenes)}")
            if total_words < 800:
                raise RuntimeError(f"10-minute narration too short ({total_words} words < 800)")

        valid_ids = {s["scene_id"] for s in scenes}
        shorts = outline.get("shorts", [])[:num_shorts]
        if len(shorts) < num_shorts:
            raise RuntimeError(f"Expected {num_shorts} shorts from LLM, got {len(shorts)}")
        for j, sh in enumerate(shorts, start=1):
            sh.setdefault("short_id", f"short_{j}")
            sh["source_scene_ids"] = [
                sid for sid in sh.get("source_scene_ids", []) if sid in valid_ids
            ] or [scenes[(j - 1) % len(scenes)]["scene_id"]]
            if not str(sh.get("narration_text", "")).strip():
                raise RuntimeError(f"Short {sh['short_id']} has empty narration_text.")

        vc = outline.get(
            "visual_continuity",
            {"style_prefix": f"{style}, consistent lighting, ", "palette": "deep slate and cyan"},
        )
        if isinstance(vc, dict) and vc.get("style_prefix"):
            sp = str(vc["style_prefix"]).strip()
            if sp and not sp.endswith(","):
                sp += ","
            vc["style_prefix"] = f"{sp} "

        print(f"[LLM] Generated {len(scenes)} scenes ({total_words} words) and {len(shorts)} shorts.")
        return {
            "topic": topic,
            "title": str(outline.get("title") or topic),
            "description": str(outline.get("description") or f"Deep dive into {topic}."),
            "hashtags": outline.get("hashtags", ["#ai", "#documentary", "#science"]),
            "visual_continuity": vc,
            "full_narration": full_narration,
            "storyboard": scenes,
            "shorts": shorts,
        }

    def unload(self) -> None:
        self._model = None
        self._tokenizer = None
        free_gpu_memory()
