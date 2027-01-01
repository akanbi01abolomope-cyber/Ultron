# JARVIS architecture: design influences and implementation

This is a redesign of the existing Python/Qt ULTRON workstation assistant, not a replacement of its action library. The existing desktop-control actions remain the execution layer.

## Design influences

### OpenAI Skydive — fast perception/action feedback

Reference: https://openai.com/index/meet-skydive/

Ideas adopted:
- Treat desktop control as a closed loop: observe the current screen, act, observe the result, and verify before continuing.
- Keep audio interaction and computer actions responsive; acknowledge longer tasks at meaningful milestones.
- Separate action execution from a safety monitor that can stop an action that is unsafe or no longer matches the user's intent.

Status:
- Existing screenshot capture, screen analysis, direct mouse/keyboard control, and action feedback are retained.
- The current implementation analyses screens on demand. A continuous live-video desktop stream is a future enhancement, not a feature claimed as complete in this branch.

### Stanford OpenJarvis — separable agent primitives

Reference: https://github.com/open-jarvis/OpenJarvis

Ideas adopted:
- Keep model selection, runtime/orchestration, agent logic, tools, and memory as separate concerns.
- Keep the provider interface replaceable instead of coupling workstation tools to one model vendor.
- Treat latency, inference cost, reliability, and local resource use as first-class operational measurements.
- Keep personal memory on the workstation even when cloud inference is selected.

Trade-off:
- This profile uses NVIDIA-hosted inference by default. The workstation actions and local memory remain local, but prompts and any submitted screen images are sent to NVIDIA's hosted endpoints. The application must not describe this mode as fully offline or fully local.

### OpenUltron — practical desktop voice assistant

Reference: https://github.com/codeWithNitish01/OpenUltron

Ideas adopted:
- A native desktop assistant should combine wake-word support, speech input/output, screen context, and real mouse/keyboard control.
- Routine reversible computer actions should not trigger a confirmation prompt for every click.
- Destructive or consequential actions should remain behind a human confirmation gate.

Existing foundations retained:
- `core/wake_word.py`: optional local “Hey Jarvis” wake-word detection.
- `core/confirm.py`: UI-issued confirmation for irreversible actions.
- `core/undo.py`: reversible-action recovery.
- `actions/ghost_pilot.py` and `actions/computer_control.py`: direct mouse and keyboard control.
- `actions/screen_processor.py`: screenshot capture and screen understanding.
- `core/action_loader.py`: discovery of the original action modules.
- `memory/`: local assistant and workspace memory.

## Current JARVIS profile

| Layer | Current selection |
|---|---|
| Main reasoning and tool calling | NVIDIA Nemotron 3 Ultra 550B-A55B |
| Screen image understanding | NVIDIA Nemotron 3.5 Super VL 120B-A12B |
| Speech output | Microsoft Edge TTS, `en-GB-RyanNeural` |
| Speech fallback | Local Windows SAPI via the existing TTS fallback |
| Desktop control | Existing Ghost Pilot and Computer Control actions |
| Memory | Existing local memory modules |
| Interface | Dark navy, cyan/blue holographic palette, restrained gold accents |

The main Nemotron 3 Ultra model is text-only. Screen understanding therefore uses a separate NVIDIA vision-language model. This avoids silently assuming that a text-only model can inspect screenshots.

## Execution flow

```text
User voice or text
       |
       v
Wake word / speech recognition / text input
       |
       v
JARVIS orchestration + Nemotron 3 Ultra
       |
       +------ local memory and context
       |
       v
Action registry and policy checks
       |
       +------ application / file / browser actions
       |
       +------ Ghost Pilot / Computer Control
       |              |
       |              v
       |        observe screen result
       |              |
       |        Nemotron Super VL
       |              |
       +<------ verify next step
       |
       v
British neural speech + HUD status
```

## Safety and trust boundaries

- A model-generated argument is not a user confirmation. Only the interface's confirmation control may approve an irreversible action.
- Mouse and keyboard automation retains PyAutoGUI's corner fail-safe.
- The assistant should verify consequential UI transitions instead of assuming that a click succeeded.
- Cloud model requests are external data transfers. API keys must stay in the ignored local configuration file and must never be committed.
- Screen capture is used only for the requested analysis or active desktop task; continuous screen streaming is not enabled by this branch.

## Work still requiring runtime validation

- Test the NVIDIA text and vision endpoints with the user's own API key.
- Test the British TTS voice and its local fallback on Windows.
- Exercise the existing desktop-control tools in real applications and dialogs.
- Verify the complete startup, wake-word, memory, and reconnect lifecycle on the target Windows machine.
