# InkVision Design System

> **Status:** Implemented in Phase 7 (`app/theme.py`, `.streamlit/config.toml`). Note: the final Streamlit palette evolved from the initial Phase 1 dark-canvas tokens below to the **warm off-white archival rag paper (`#F4F1EA`)** background paired with **graphite (`#1E2126`)** readout/masthead surfaces, **Prussian fountain-pen blue (`#1D4263`)**, and **Drafting Amber (`#E0A33A`)** accents, while retaining the typography stack, hairline geometry, calligraphy guides, nearest-neighbor `28×28` previews, and ambiguity cues.

## 1. Visual Identity & Direction

**Concept:** *Precision Digital Writing Laboratory* — drawing from archival ink bottles, darkroom optical tables, millimeter drafting grids, and typographic specimen sheets.

InkVision treats handwritten character recognition as a transparent optical measurement tool rather than a decorative AI showcase. Every surface stays matte, quiet, and high-contrast so handwritten ink strokes, preprocessed `28×28` tensors, and probability readouts remain the primary focal points.

## 2. Color Tokens

All contrast ratios below are verified against WCAG 2.1 luminance calculations.

### Surfaces & Structure
| Token | Hex | Role |
|---|---|---|
| `--bg-canvas` | `#0E0F11` | Primary application viewport background (obsidian graphite) |
| `--bg-surface` | `#14161A` | Primary bench panels, input well surround, specimen plates |
| `--bg-elevated` | `#1B1E24` | Active controls, dropdowns, hovered table rows |
| `--border-rule` | `#2A2F38` | `1px` structural hairlines dividing sections and matrix cells |
| `--border-strong` | `#3D4452` | Focused input borders, canvas frame, active tab underline |
| `--grid-guide` | `#232730` | Faint baseline, x-height, and millimeter guides inside drawing wells |

### Typography & Foreground
| Token | Hex | Contrast on `#0E0F11` | Contrast on `#14161A` | Contrast on `#1B1E24` | Role |
|---|---|---|---|---|---|
| `--text-primary` | `#F2EFE9` | 16.71:1 | 15.78:1 | 14.55:1 | Headlines, predicted glyph, primary copy (warm paper) |
| `--text-secondary` | `#C8C3B8` | 10.92:1 | 10.31:1 | 9.50:1 | Labels, technical prose, axis captions (aged parchment) |
| `--text-muted` | `#918E86` | 5.86:1 | 5.53:1 | 5.10:1 | Metadata, specimen indices, disabled hints |

### Accent & Functional Status
InkVision uses **one** restrained primary accent — **Drafting Amber** — rather than multi-hue gradients.

| Token | Hex | Contrast on `#0E0F11` | Role |
|---|---|---|---|
| `--accent-amber` | `#E0A33A` | 8.65:1 | Active control state, top prediction marker, confidence bar fill |
| `--accent-amber-ink` | `#0E0F11` | 8.65:1 on `#E0A33A` | Text/icon on solid amber button fill |
| `--accent-amber-wash` | `#E0A33A1F` | Decorative tint | Subtle highlighted row background (`12%` opacity) |
| `--status-ok` | `#6FBF73` | 8.56:1 | Verified checks, passing validation indicators |
| `--status-error` | `#E07A74` | 6.58:1 | Invalid uploads, inference or artifact errors |
| `--status-info` | `#7AB0D4` | 8.21:1 | Neutral diagnostic notices (orientation notes, dataset disclaimers) |

## 3. Typography

| Role | Primary Font | Fallback Stack | Weight & Tracking |
|---|---|---|---|
| Display / Editorial Masthead | `Instrument Serif` | `Newsreader`, `Georgia`, serif | `400`, tight `-0.01em` |
| UI / Body Copy | `IBM Plex Sans` | `system-ui`, `-apple-system`, sans-serif | `400` / `500` / `600`, normal |
| Metrics / Indices / Code | `IBM Plex Mono` | `ui-monospace`, `SFMono-Regular`, monospace | `400` / `500`, `font-variant-numeric: tabular-nums` |

### Type Scale
- **Masthead:** `2.5rem` (40px), line-height `1.05`
- **Section Heading:** `1.25rem` (20px), line-height `1.25`
- **Predicted Specimen Glyph:** `4.5rem` (72px), line-height `1.0`, rendered in `IBM Plex Mono` or editorial serif depending on legibility verification (`0` vs `O`, `1` vs `l` vs `I` must remain visually unambiguous)
- **Body:** `0.9375rem` (15px), line-height `1.55`
- **Technical Label / Table Header:** `0.75rem` (12px), uppercase, tracking `0.08em`

## 4. Layout, Spacing & Geometry

- **Base spacing unit:** `4px` (`4`, `8`, `12`, `16`, `24`, `32`, `48`, `64`).
- **Grid:** Centered container, max width `1180px`, `24px` gutter on desktop, single-column collapse below `768px`.
- **Structural separation:** Prefer `1px` `--border-rule` hairlines and whitespace over heavy cards or shadows.
- **Border radius:** Sharp architectural geometry — `0px` for layout frames and tables, `2px`–`4px` maximum for buttons, badges, and input controls.
- **Elevation:** Flat layered tones (`#0E0F11` → `#14161A` → `#1B1E24`); no diffuse drop shadows.

## 5. Handwriting-Inspired Details

Details stay subtle and functional:
1. **Calligraphy rule lines:** Faint horizontal ascender, x-height, and baseline guides (`--grid-guide`) inside the canvas well to help users write characters consistently.
2. **Specimen numbering:** Monospaced index tags (`CLASS 00–61`, `TOP-01`–`TOP-05`) anchored at corners of result plates.
3. **True tensor preview:** Side-by-side display of the raw drawn/uploaded stroke and the exact `28×28` preprocessed grayscale bitmap fed to the model (crisp nearest-neighbor scaling, no bilinear blur).
4. **Ambiguity cues:** Explicit visual annotation when top predictions fall into known confusable groups (e.g., `0 / O / o`, `1 / I / l`).

## 6. Planned Streamlit Layout Blueprint

To be implemented in a later phase (`app/streamlit_app.py` and `app/components/`):

1. **Top Masthead:** Wordmark (`InkVision`), concise subtitle, active model selector, and honest build/artifact indicator.
2. **Primary Recognition Bench (2 columns, `55% / 45%`):**
   - **Left (Input Well):** Mode toggle (`Draw` / `Upload`), square drawing canvas with stroke-width & clear controls, or image uploader accepting standard grayscale/RGB character images.
   - **Right (Readout Plate):** Large predicted character with unambiguous class tag (digit / uppercase / lowercase), ranked Top-5 probability bars (single hairline tracks filled in `--accent-amber`), and crisp `28×28` preprocessed input preview.
3. **Secondary Technical Views (flat underline tabs):**
   - `Model Comparison` — Verified classical ML vs. PyTorch CNN metrics (populated only from saved evaluation artifacts).
   - `Error Analysis` — Confusion matrix slices and top misclassified pairs.
   - `Dataset & Notes` — EMNIST ByClass attribution, orientation note, and known single-character limitations.

## 7. Motion & Accessibility

- Keep transitions minimal (`120ms`–`180ms` opacity/color state changes on controls only); honor `prefers-reduced-motion: reduce`.
- Every interactive control must maintain visible keyboard focus outlines (`2px solid #E0A33A`, `2px` offset).
- Never encode prediction confidence or validation errors by color alone — pair with numeric percentages, class labels, and clear text messages.
- Distinguish `0` / `O` / `o` and `1` / `I` / `l` with explicit group tags (`digit`, `uppercase`, `lowercase`) alongside the rendered glyph.

## 8. Explicit Anti-Patterns (Disallowed)

- Purple, indigo, or neon gradient backgrounds or accents.
- Glassmorphism, frosted cards, or floating blur blobs.
- Oversized rounded SaaS cards (`border-radius >= 12px`) with drop shadows.
- Decorative hero illustrations, fake live-telemetry counters, or idle animations.
- Default Streamlit chrome, bright red primary buttons, or unstyled dataframe dumps.
