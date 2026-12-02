---
name: Spectra Kinetic Industrial
colors:
  surface: '#101319'
  surface-dim: '#101319'
  surface-bright: '#363940'
  surface-container-lowest: '#0b0e14'
  surface-container-low: '#191c22'
  surface-container: '#1d2026'
  surface-container-high: '#272a31'
  surface-container-highest: '#32353b'
  on-surface: '#e1e2eb'
  on-surface-variant: '#bbcabf'
  inverse-surface: '#e1e2eb'
  inverse-on-surface: '#2d3037'
  outline: '#86948a'
  outline-variant: '#3c4a42'
  surface-tint: '#4edea3'
  primary: '#4edea3'
  on-primary: '#003824'
  primary-container: '#10b981'
  on-primary-container: '#00422b'
  inverse-primary: '#006c49'
  secondary: '#4cd7f6'
  on-secondary: '#003640'
  secondary-container: '#03b5d3'
  on-secondary-container: '#00424e'
  tertiary: '#d0bcff'
  on-tertiary: '#3c0091'
  tertiary-container: '#b090ff'
  on-tertiary-container: '#4600a7'
  error: '#ffb4ab'
  on-error: '#690005'
  error-container: '#93000a'
  on-error-container: '#ffdad6'
  primary-fixed: '#6ffbbe'
  primary-fixed-dim: '#4edea3'
  on-primary-fixed: '#002113'
  on-primary-fixed-variant: '#005236'
  secondary-fixed: '#acedff'
  secondary-fixed-dim: '#4cd7f6'
  on-secondary-fixed: '#001f26'
  on-secondary-fixed-variant: '#004e5c'
  tertiary-fixed: '#e9ddff'
  tertiary-fixed-dim: '#d0bcff'
  on-tertiary-fixed: '#23005c'
  on-tertiary-fixed-variant: '#5516be'
  background: '#101319'
  on-background: '#e1e2eb'
  surface-variant: '#32353b'
typography:
  headline-xl:
    fontFamily: Geist
    fontSize: 36px
    fontWeight: '600'
    lineHeight: 44px
    letterSpacing: -0.03em
  headline-xl-mobile:
    fontFamily: Geist
    fontSize: 26px
    fontWeight: '600'
    lineHeight: 32px
    letterSpacing: -0.02em
  headline-lg:
    fontFamily: Geist
    fontSize: 24px
    fontWeight: '600'
    lineHeight: 32px
    letterSpacing: -0.02em
  headline-md:
    fontFamily: Geist
    fontSize: 18px
    fontWeight: '600'
    lineHeight: 24px
    letterSpacing: -0.01em
  headline-sm:
    fontFamily: Geist
    fontSize: 15px
    fontWeight: '500'
    lineHeight: 20px
    letterSpacing: -0.005em
  body-lg:
    fontFamily: Geist
    fontSize: 15px
    fontWeight: '400'
    lineHeight: 22px
  body-md:
    fontFamily: Geist
    fontSize: 13px
    fontWeight: '400'
    lineHeight: 18px
  body-sm:
    fontFamily: Geist
    fontSize: 12px
    fontWeight: '400'
    lineHeight: 16px
  label-mono-lg:
    fontFamily: JetBrains Mono
    fontSize: 14px
    fontWeight: '500'
    lineHeight: 18px
    letterSpacing: -0.01em
  label-mono-md:
    fontFamily: JetBrains Mono
    fontSize: 12px
    fontWeight: '500'
    lineHeight: 16px
    letterSpacing: 0em
  label-mono-sm:
    fontFamily: JetBrains Mono
    fontSize: 11px
    fontWeight: '500'
    lineHeight: 14px
    letterSpacing: 0.02em
  telemetry-metric:
    fontFamily: JetBrains Mono
    fontSize: 22px
    fontWeight: '600'
    lineHeight: 26px
    letterSpacing: -0.02em
rounded:
  sm: 0.125rem
  DEFAULT: 0.25rem
  md: 0.375rem
  lg: 0.5rem
  xl: 0.75rem
  full: 9999px
spacing:
  gutter: 1rem
  gutter-desktop: 1.25rem
  margin: 1rem
  margin-desktop: 1.5rem
  space-xs: 0.25rem
  space-sm: 0.5rem
  space-md: 0.75rem
  space-lg: 1rem
  space-xl: 1.5rem
---

## Brand & Style

This design system delivers an industrial-grade telemetry and machine-vision interface designed for mission-critical optical sorting pipelines and hazardous WEEE recycling installations. Drawing architectural rigor from Linear and Vercel, paired with the dense data ergonomics of Datadog and Stripe, the aesthetic embodies **Precision Industrial-Tech**. 

The UI evokes clinical control, sub-millisecond reaction speeds, and physical plant safety. It intentionally strips away decorative consumer patterns, corporate fluff, and scrap-market financial metrics to focus purely on high-throughput optical classification, robotic pneumatic ejection status, optical spectroscopy readings, and Annex VII hazard containment.

Key stylistic tenets:
- **Hairline Precision**: 1px crisp structural grid borders delineating sensor pipelines and feed channels.
- **Instrument-Grade Contrast**: Pitch charcoal backdrops paired with luminescent spectrum-keyed classification indicators.
- **Zero Jitter**: Tabular numeric alignments across all high-frequency optical readouts and pneumatics duty cycles.
- **Tactile Telemetry**: Hardware-informed state toggles, status pills with sub-pixel borders, and raw mechanical instrumentation.

## Colors

The palette operates strictly in dark mode, optimizing sustained visual focus in dimly lit recycling control rooms and plant operations centers.

### Canvas & Structural Tiers
- **Canvas Base**: `#0A0C10` (Master background, zero-glare base)
- **Surface Elevation 1**: `#0F1218` (Structural sidebars, telemetry rails, table headers)
- **Surface Elevation 2**: `#161B22` (Card modules, sorter feed containers, modal overlays)
- **Surface Elevation 3**: `#1C2128` (Interactive hover states, active feed slots, popovers)

### Borders & Dividing Grids
- **Hairline Subtle**: `#21262D` (Primary data grids, module separators, table row dividers)
- **Border Active/Focus**: `#30363D` (Interactive element edges, focused data cells, card outlines)
- **Border Highlight**: `#484F58` (Selected feed channels, active robotic actuator indicators)

### Typography & Foreground
- **Text Primary**: `#F0F6FC` (Crucial readings, active statuses, material IDs)
- **Text Secondary**: `#8B949E` (Metadata, units of measurement, axis titles, column labels)
- **Text Tertiary / Muted**: `#484F58` (Disabled actions, inactive valve indexes, timestamps)

### 6 WEEE Material Classes
- **Class 1 (High-Grade PCB)**: `#10B981` (Emerald) — Spectral signature: precious metals / gold-bearing circuit boards.
- **Class 2 (IC Molds & Chips)**: `#8B5CF6` (Violet) — Silicon-rich package sorter track.
- **Class 3 (Battery Pack Units - Annex VII Explosive Hazard)**: `#EF4444` (Crimson) — Immediate mechanical diverter alert, high-risk safety halt.
- **Class 4 (BFR Polymers - RoHS Hazardous)**: `#F59E0B` (Amber) — Brominated flame retardants requiring segregated pyrolysis isolation.
- **Class 5 (Metallic Heat Sinks)**: `#06B6D4` (Sky Cyan) — High-purity aluminum and extrusion alloys.
- **Class 6 (Copper Wire Harnesses)**: `#F97316` (Warm Copper) — High-ductility non-ferrous cable separation.

Material colors must be applied with accompanying semi-transparent background washes (8% to 15% opacity) and hairline 1px borders to maintain technical legibility without visual blooming.

## Typography

The type system pairs **Geist** for crisp human-readable interface controls and section headers with **JetBrains Mono** for all sensor telemetry, optical wavelengths, belt positions, actuator timings, and tabular columns.

### Execution Rules
- `font-feature-settings: "tnum" on, "zero" on` is universally mandated for JetBrains Mono to prevent layout jitter during 60 FPS live-feed metric shifts.
- Header treatments utilize tight negative tracking to maintain a dense, engineering-first aesthetic.
- Telemetry labels (`label-mono-sm`) always default to uppercase with slight positive tracking (`0.02em`) when annotating hardware channels, actuator states, or error codes (e.g., `ACT-VALVE-048: ACTIVE`).
- Critical readings (e.g., optical confidence percentage, belt velocity `m/s`, NIR frequency `nm`) must use `telemetry-metric` or `label-mono-md` to maintain zero-variance horizontal alignment with Stripe-style columnar data.

## Layout & Spacing

The interface employs a dense, compact layout architecture designed for multi-monitor sorting operator consoles and ruggedized field tablets. 

### Grid & Density
- **Layout Model**: Fluid, multi-pane structural framework with 12 columns across primary viewport areas. Fixed-width operational sidebars (260px) anchor the peripheral hardware controls.
- **Gutters & Margin Structure**: Desktop relies on `1.25rem` gutters and `1.5rem` outer canvas boundaries. Module interiors use a disciplined 4px/8px modular base scale (`0.25rem` through `1.5rem`) to maximize screen real estate and reduce eye travel across belt status visualizations.
- **Reflow Rules**:
  - **Desktop (>= 1280px)**: 12-column live camera feed, high-density telemetry table, pneumatic grid matrix, and alert rail displayed simultaneously.
  - **Tablet / Industrial Panel (768px - 1279px)**: Split viewport; primary sorting lane persists on top, telemetry tables collapse into tabbed data drawers. Gutters drop to `1rem`.
  - **Mobile / Field Diagnostic (< 768px)**: Single column stack, primary sorting belt rendered as an abstract vector status bar; dense tables convert to horizontal scrolling tabular cards. Margin compresses to `1rem`.

## Elevation & Depth

This design system avoids diffuse, blurry drop shadows in favor of **structural depth through hairline borders and tonal surfaces**. The design is purely tactile and physical:

- **Flat Coplanar Surfaces**: Depth is denoted exclusively by stepping background tones (`#0A0C10` -> `#0F1218` -> `#161B22`) bound together by crisp 1px borders (`#21262D`).
- **Target Indicators & Overlays**: Floating inspection reticles, targeted WEEE bounding boxes, and critical Annex VII hazard banners use solid dark surfaces (`#161B22`) with colored 1px stroke boundaries matched to the material class color (e.g., 1px solid `#EF4444` for battery alerts).
- **Zero Diffuse Glow**: Backdrops are opaque. When overlays require contrast separation from continuous video feeds or 2D sensor plots, apply a strictly controlled 1px inset ring (`box-shadow: inset 0 0 0 1px #30363D`) and a neutral backdrop scrim (`rgba(10, 12, 16, 0.85)`).
- **Physical Inset States**: Recessed elements like toggles, inactive actuator valves, and sensor track troughs use a recessed dark fill (`#0A0C10`) with a 1px border (`#21262D`).

## Shapes

The design system uses a strict **Soft (`1`)** shape language to reinforce the feel of machined equipment, instrumentation bezels, and computational terminals.

- Standard buttons, table rows, input fields, and metric tiles use `0.25rem` (4px) corner radii.
- Larger structural card enclosures and video streaming containers scale to `0.5rem` (8px / `rounded-lg`).
- Continuous pill shapes are strictly prohibited except for micro status indicator dots (4px-6px static circles) and hardware ping pulses. Cards, metric tags, and badges must remain rectangular with 4px corners to honor the industrial grid.

## Components

### Buttons & Hardware Controls
- **Primary Action (Run / Calibrate / Eject Test)**: Background `#161B22`, border 1px solid `#30363D`, text `#F0F6FC`. On hover: border transitions to `#484F58`, background to `#1C2128`.
- **Destructive / Hazard Override (E-Stop / Purge Line)**: Background `rgba(239, 68, 68, 0.1)`, border 1px solid `#EF4444`, text `#EF4444`.
- **Sizing**: Compact height (32px default, 26px dense). Typeface: `Geist` 13px weight 500. Padding: 8px 12px.

### Material Telemetry Badges & Chips
- Designed to label detected debris on the fly without masking underlying camera stream coordinates.
- Height: 20px. Radius: 2px (machined tag aesthetic).
- Typography: `JetBrains Mono` 11px uppercase, font-weight 500.
- Construction: Semi-transparent material fill (10% alpha), 1px solid border at 40% alpha of the material class, solid foreground text.
  - *Example (Class 1 PCB)*: Background `rgba(16, 185, 129, 0.1)`, border `1px solid rgba(16, 185, 129, 0.4)`, text `#10B981`.
  - *Example (Class 3 Battery)*: Background `rgba(239, 68, 68, 0.15)`, border `1px solid rgba(239, 68, 68, 0.6)`, text `#EF4444`.

### Data Tables (Stripe/Linear Inspired)
- **Container**: Border 1px solid `#21262D`, background `#0F1218`.
- **Header Row**: Background `#0A0C10`, height 32px, text `#8B949E`, 11px JetBrains Mono uppercase, border-bottom 1px solid `#21262D`.
- **Data Rows**: Height 36px, border-bottom 1px solid `#21262D`, alternating row hover `#161B22`.
- **Cell Typography**: Tabular numerals enabled. Latency, optical coordinates `(X, Y, Z)`, pneumatic manifold delay (`ms`), and mass estimates strictly right-aligned with JetBrains Mono.

### Input Fields & Selects
- Height 32px, background `#0A0C10`, border 1px solid `#21262D`, text `#F0F6FC`.
- Focus state: Border 1px solid `#30363D` with no outer ring glow.
- Inline prefix unit indicators (e.g., `BAR`, `PSI`, `MS`, `NM`, `MM/S`) set in JetBrains Mono 11px text `#484F58`.

### Checkboxes & Toggle Gates
- Checkbox: 14x14px square, radius 2px, border 1px solid `#30363D`, unchecked background `#0A0C10`, checked background `#10B981` with black checkmark icon.
- Hardware Toggle: Machined sliding switch, 30x16px, background `#161B22`, 1px border `#30363D`. Active position colored by relevant material class.

### Specialized Industrial Components
- **Pneumatic Ejection Manifold Matrix**: An array of 64 to 256 miniature square indicators (each 8x8px) mapping the physical pneumatic air-jet nozzles across the width of the belt. State `OFF` (`#161B22`), state `FIRING` (Material color with 0ms transition decay).
- **Hazard Containment Banner**: Edge-to-edge warning ribbon anchored at the viewport summit whenever an Annex VII Battery Pack Unit is identified. Striped border pattern using `#EF4444` and `#0A0C10` with real-time diverter lock-out confirmation status.