# Fish Voice

MiraSpeak module. Adds one cloud speech engine for Fish Audio. Point the base URL at OpenRouter or any other OpenAI-compatible `/audio/speech` host, then set Fish voices and Drama directions.

It needs MiraSpeak with module API 1, engine modules (`voice_engine`), and page tabs and folds.

## Install

In MiraSpeak, open **Integrations → Modules → Install from URL…** and paste the MiraSpeak-modules tree link for this folder after it is tagged.

It asks for **voice engine**, **network**, and **speak**. A Python module runs inside MiraSpeak with the same access as the app.

Then open **Voice engines → Fish Voice**. Under **Connection**, save the API key and pick the model. The base URL is under **Advanced**. Under **Voices**, add a name and a Fish voice id, and press **Test** to hear it. Under **Directions**, open a style to change how everyone, or one persona, acts it. The **Usage** tab counts the bytes sent to Fish, and can stop at a limit. Then pick Fish S3 Pro or Fish Drama 3 on the persona or Speak engine chip.

Default base URL: `https://openrouter.ai/api/v1`. Use `https`, or `http` to localhost.

Example Fish voice id: `93b713ce8b9c4509a11334da8a6b5d44`.

## Models

| Model | Directions |
| --- | --- |
| `fish-audio/s3-pro` | Plain text. Styles are ignored. |
| `fish-audio/drama-3` | A `[direction]` prefix from the style table, a persona override, or a direction typed on the line. |

A model id that contains `drama` uses the direction table. Any other id speaks plain text.

S3 Pro and Drama 3 stream PCM at 44.1 kHz unless the response names another rate. MP3 is decoded as a whole clip.

## License

The module code is [MIT](../LICENSE).
