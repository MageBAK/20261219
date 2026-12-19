# English YouTube Short generator

Generate one original 30-second vertical video from the US YouTube popular chart.

## Pipeline

1. Read the first 50 US popular chart entries and select the highest-ranked English video published within 24 hours, with duration at most 60 seconds. YouTube Data API does not expose a definitive Shorts flag. This is a short-duration proxy and may include regular videos. Language uses declared audio or metadata language, then an ASCII title with common English words.
2. Gemma via llama.cpp generates a 60–75 word narration, an original title, a thumbnail plan and six scenes. Invalid model output is retried up to three times.
3. Stable Diffusion Turbo generates a thumbnail and six scene images. Images are generated directly at 1080×1920, matching the video frame size. Category templates control the thumbnail prop and caption background. Video remains 1080×1920 at 24 FPS.
4. eSpeak NG produces English speech. FFmpeg fits it to 30 seconds and renders alternating centered 100–108% zooms, a title hook and timed captions.
5. The workflow saves the MP4, thumbnail, plan and images as an Actions artifact. Nothing is posted to YouTube.

## GitHub Actions

Set repository Actions secrets:

- `YOUTUBE_API_KEY` — YouTube Data API v3 key.

Optionally set Actions variable `LLAMA_REF` to a compatible llama.cpp commit or tag. The default is upstream master. Run **Generate English Short** under Actions. CPU inference may take considerable time and consume substantial runner resources. If no eligible chart entry exists, the job fails without generating a substitute.

## Minimum-resource settings

The workflow downloads Gemma 4 E2B IQ1_S from Xylolabs (approximately 2.35 GB), uses a 4096-token context, and runs SD-Turbo with one inference step and guidance scale 0 at 1080×1920. Native high-resolution generation can exceed the memory or time limits of hosted runners and may introduce visual artifacts. Extreme quantization may reduce narration and JSON reliability. Actions uses one llama slot and stops Gemma after planning, before loading SD-Turbo, to reduce peak memory. A compatible llama.cpp revision is required. The workflow does not use the former GEMMA_GGUF_URL secret.

## Category layouts

The 15 templates live in `shorts/styles.py`. They set background prompts, fonts, subtitle word counts, emphasis colors, animation and hook timing. Unknown categories use category 24. The model supplies candidate noun highlights from the narration. A block without a matching noun remains unhighlighted.

The canvas is 1080×1920 at 24 FPS. Hook and caption centers are at 16% and 65% of height. Thumbnail lettering is composited onto a controlled, category-colored plaque at 48% height. The generated background may also contain a sign. Caption text is sized within the project safe bounds, with a reserved margin for outlines. SD-Turbo with guidance 0 cannot apply negative conditioning. The prompt includes avoidance instructions. For a compatible model with classifier-free guidance, set SD_GUIDANCE_SCALE above 1 to enable the shared negative prompt.

Run `python -m shorts.fonts` before local rendering to download and prepare the category fonts with distinct family names for accurate weight selection. Actions installs them automatically. The layout ratios are project settings and may need adjustment for device UI overlays.

See `examples/sports.json` for a fictional category 17 example.

## Actions caching

Pip downloads and the compiled llama-server build are cached automatically. The build cache is keyed by the llama.cpp commit and runner platform.

To enable caching of the default public SD-Turbo weights, set the repository Actions variable `CACHE_PUBLIC_SD_MODEL` to `true`. Set `SD_CACHE_VERSION` to a new value to refresh that cache. Model downloads in the generation step disable implicit Hugging Face authentication. GGUF files, credentials and generated videos are never cached. The optional model cache uses GitHub Actions cache storage and may be evicted.

## Local use

Install Python 3.11, FFmpeg with libx264 and libass, eSpeak NG and DejaVu fonts. Install `requirements-image.txt`, start a compatible llama-server on port 8080 with your GGUF, set `YOUTUBE_API_KEY`, then run `python -m shorts plan`, stop llama-server, and run `python -m shorts render` to release model memory before image generation. The `python -m shorts` command runs both stages in one command and leaves the external server running. Set `LLM_URL` or `SD_MODEL` to override the local server or diffusion model.

Run tests with `python -m unittest discover -s tests -v`.

## Limitations

Captions use proportional word timing, so they may drift from speech. SD-Turbo disables classifier-free guidance, so negative prompts cannot be applied by the default image pipeline. Review generated facts and imagery before publishing. The YouTube chart is a regional popularity chart and does not establish an absolute ranking of all US Shorts.
