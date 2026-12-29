# Fish Audio

MiraSpeak module. Adds one cloud speech engine for Fish Audio. Pick Fish Audio, OpenRouter, or your own OpenAI-compatible server, then set Fish voices and Drama directions.

It needs MiraSpeak with module API 1, engine modules (`voice_engine`), and page tabs and folds.

## Install

In MiraSpeak, open **Integrations → Modules → Install from URL…** and paste the MiraSpeak-modules tree link for this folder after it is tagged.

It asks for **voice engine**, **network**, and **speak**. A Python module runs inside MiraSpeak with the same access as the app.

Then open **Voice engines → Fish Audio**. Under **Connection**, pick the service, save its API key, and pick the model. Under **Voices**, add a name and a Fish voice id, and press **Test** to hear it. Under **Directions**, open a style to change how everyone, or one persona, acts it. The **Usage** tab counts the bytes sent to Fish, and can stop at a limit. Then pick Fish S3 Pro or Fish Drama 3 on the persona or Speak engine chip.

## Services

| Service | Key | Notes |
| --- | --- | --- |
| Fish Audio | From your Fish Audio account | Fish Audio's own API (`/v1/tts`). Needs API credit; credits of the fish.audio app don't count. Has a free S3 Pro and a latency setting. |
| OpenRouter | From your OpenRouter account | Can write the cost of each request to the log. |
| Other server | Optional for a server on this PC | Any OpenAI-compatible `/audio/speech` host. Use `https`, or `http` to localhost. |

Each service keeps its own key. Voices, directions, and the usage meter are shared, and the same Fish voice id works on Fish Audio and OpenRouter.

A new install starts with seven voices: Sultry Confidante, Cute anime girl, Anime, Anime Girl Voice, Confident Baddie, Sarcastic Goth Girl, and Confident AI Friend. Remove the ones you don't want. A saved voice list is never changed.

## Models

| Model | Directions |
| --- | --- |
| `fish-audio/s3-pro` | A `[direction]` prefix from the style table, a persona override, or directions typed on the line. |
| `fish-audio/s3-pro-free` | Fish Audio only. S3 Pro at no cost under fair-use limits, at normal pace. Not counted by the usage meter. |
| `fish-audio/drama-3` | The same as S3 Pro. |

Directions are free-form: write `[teasing, trying not to laugh]` at the start of a sentence, or a sound such as `[small laugh]` where it happens. A sound at the start keeps the chosen style. **Base direction** on the Directions tab, such as `soft, warm`, joins every line, for everyone or one persona: with a `[teasing]` line, Fish gets `[soft, warm, teasing]`. Keep it to a few words, since each line is billed with it. A model id that contains `drama` or `s3-pro` takes directions. Any other id speaks plain text. OpenRouter and other servers take any model id. Fish Audio does not: it would serve and bill an unknown id as S3 Pro.

S3 Pro and Drama 3 stream PCM at 44.1 kHz unless the response names another rate. MP3 is decoded as a whole clip.

## License

The module code is [MIT](../LICENSE).
