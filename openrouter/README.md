# OpenRouter

MiraSpeak module. Adds two cloud speech engines: OpenRouter Fish Audio, and any OpenAI-compatible `/audio/speech` server.

It needs MiraSpeak with module API 1 and engine modules (`voice_engine`).

## Install

In MiraSpeak, open **Integrations → Modules → Install from URL…** and paste the MiraSpeak-modules tree link for this folder after it is tagged.

It asks for **voice engine**, **network**, and **speak**. A Python module runs inside MiraSpeak with the same access as the app.

Then open **Voice engines → OpenRouter**. Save an OpenRouter key, add a voice alias and a Fish voice id, and pick Fish S3 Pro or Fish Drama 3 on the persona or Speak engine chip.

Example Fish voice id: `93b713ce8b9c4509a11334da8a6b5d44`.

## Models

| Model | Directions |
| --- | --- |
| `fish-audio/s3-pro` | Plain text. Styles are ignored. |
| `fish-audio/drama-3` | A `[direction]` prefix from the style table, a persona override, or a direction typed on the line. |

S3 Pro and Drama 3 stream PCM at 44.1 kHz unless the response names another rate. MP3 is decoded as a whole clip.

## OpenAI-compatible

Open **Voice engines → OpenAI speech**. Set an `https` base URL, or `http` to localhost. The key is optional.

## License

The module code is [MIT](../LICENSE).
