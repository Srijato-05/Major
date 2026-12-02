---
name: Obsidian Telemetry
colors:
  surface: '#10141a'
  surface-dim: '#10141a'
  surface-bright: '#353940'
  surface-container-lowest: '#0a0e14'
  surface-container-low: '#181c22'
  surface-container: '#1c2026'
  surface-container-high: '#262a31'
  surface-container-highest: '#31353c'
  on-surface: '#dfe2eb'
  on-surface-variant: '#bbcabf'
  inverse-surface: '#dfe2eb'
  inverse-on-surface: '#2d3137'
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
  background: '#10141a'
  on-background: '#dfe2eb'
  surface-variant: '#31353c'
typography:
  headline-xl:
    fontFamily: Geist
    fontSize: 32px
    fontWeight: '600'
    lineHeight: 38px
    letterSpacing: -0.02em
  headline-xl-mobile:
    fontFamily: Geist
    fontSize: 24px
    fontWeight: '600'
    lineHeight: 30px
    letterSpacing: -0.015em
  headline-lg:
    fontFamily: Geist
    fontSize: 24px
    fontWeight: '600'
    lineHeight: 30px
    letterSpacing: -0.015em
  headline-sm:
    fontFamily: Geist
    fontSize: 18px
    fontWeight: '500'
    lineHeight: 24px
    letterSpacing: -0.01em
  body-lg:
    fontFamily: Geist
    fontSize: 15px
    fontWeight: '400'
    lineHeight: 22px
    letterSpacing: -0.005em
  body-md:
    fontFamily: Geist
    fontSize: 13px
    fontWeight: '400'
    lineHeight: 18px
  body-sm:
    fontFamily: Geist
    fontSize: 11px
    fontWeight: '400'
    lineHeight: 15px
  label-lg:
    fontFamily: JetBrains Mono
    fontSize: 13px
    fontWeight: '500'
    lineHeight: 18px
    letterSpacing: -0.01em
  label-md:
    fontFamily: JetBrains Mono
    fontSize: 11px
    fontWeight: '500'
    lineHeight: 15px
    letterSpacing: 0.02em
  label-sm:
    fontFamily: JetBrains Mono
    fontSize: 10px
    fontWeight: '500'
    lineHeight: 13px
    letterSpacing: 0.04em
rounded:
  sm: 0.125rem
  DEFAULT: 0.25rem
  md: 0.375rem
  lg: 0.5rem
  xl: 0.75rem
  full: 9999px
spacing:
  gutter: 0.75rem
  margin: 1rem
  gutter-desktop: 1rem
  margin-desktop: 1.5rem
  space-xs: 0.125rem
  space-sm: 0.25rem
  space-md: 0.5rem
  space-lg: 0.75rem
  space-xl: 1rem
---

## Brand & Style

This design system is engineered for mission-critical industrial optical sorting, automated scrap stream identification, and real-time physical telemetry. The core personality is hyper-precise, technical, unyielding, and calm under operational pressure. Built for controls engineers, factory floor automation technicians, and plant operational heads, the interface prioritizes ultra-dense legibility, instant visual triage, and mathematical predictability.

The aesthetic fuses modern developer platform minimalism (inspired by Linear and Vercel) with high-density physical instrumentation:
- **Zero Distraction:** Unembellished dark obsidian surfaces devoid of decorative blurs or non-functional gradients.
- **Instrument-Grade High Contrast:** Pure signal against noise. Visual weight is reserved strictly for real-time states, optical stream anomalies, and physical material classification.
- **Crisp Structural Architecture:** Hairline division, tabular monospaced alignment, and compact spatial efficiency that maximize screen real estate across high-throughput scanning consoles.

## Colors

The color palette operates as a functional classification matrix for real-time optical sorting:

- **Primary (`#10B981` — Emerald):** Signifies calibrated PCB substrate identification, optimal chute throughput, and verified active telemetry status.
- **Secondary (`#06B6D4` — Cyan):** Reserved for thermal instrumentation, heat sink detection, and sensor optical alignment indicators.
- **Tertiary (`#8B5CF6` — Electric Violet):** Encodes integrated circuit (IC) presence, high-value component tracking, and compute core loads.
- **Neutral (`#0D1117` — Deep Slate Base):** The foundational substrate with canvas floor at `#090B0E` and nested container levels at `#161B22` and `#21262D`.

### Domain Telemetry Accents
- **Hazard Battery / Critical Rejection (`#EF4444` — Safety Crimson):** Flame, lithium thermal runaway, high-hazard separation, and mechanical fault flags.
- **Polymers / Secondary Stream (`#F59E0B` — Bright Amber):** Non-conductive structural plastics, optical sorting warnings, and sensor recalibration notices.
- **Wire & Conductors (`#F97316` — Warm Copper):** Copper strand feeds, motor driver loads, and uninsulated trace warnings.

Subtle hairline borders leverage `rgba(255, 255, 255, 0.08)` on standard surfaces, lifting to `rgba(255, 255, 255, 0.16)` on active interaction or targeted sensor channels.

## Typography

Typography prioritizes tabular scanning stability, metric readability, and visual discipline:

- **Primary Interface (Geist):** Used across structural titles, navigation labels, and narrative status descriptions. Tight tracking (-0.01em to -0.02em) maintains a clean, compact modern tool feel.
- **Telemetry & Metrology (JetBrains Mono):** Mandated for all sensor readouts, physical coordinate streams (X/Y/Z), confidence intervals, batch timestamps, and serial IDs. Monospaced alignment eliminates layout shifting during high-frequency data refresh rates (up to 120Hz).
- **Tabular Figures (`tnum`):** All numbers within UI components must have tabular figures active by default.

## Layout & Spacing

The layout operates on a compact, mathematical 4px grid philosophy designed for high-density information display.

- **Grid Architecture:** Multi-pane fixed/fluid hybrid structure. Toolbars, coordinate strips, and telemetry rails conform to fixed widths (56px collapsed rail, 280px inspection inspector), while the optical viewport and spatial scatter plots flex fluidly.
- **Gutters & Canvases:** 12px (`0.75rem`) mobile gutter, scaling to 16px (`1rem`) on desktop. Section margins scale from 16px (`1rem`) to 24px (`1.5rem`) on wide operational displays (1920x1080 and 4K control walls).
- **Component Density:** Extreme structural economy. Internal padding is dialed to `space-sm` (4px) and `space-md` (8px) for compact data tables and parameter meters, preserving maximum screen space for live spectral/optical feeds.

## Elevation & Depth

Visual hierarchy is maintained through flat tonal layering and precise hairline borders rather than heavy simulated shadows:

- **Ground Level (Canvas):** `#090B0E` serves as the global backdrop floor.
- **Tier 1 (Panels & Shell):** `#0D1117` encapsulated with hairline border `rgba(255, 255, 255, 0.08)`.
- **Tier 2 (Cards & Inspectors):** `#161B22` bounded by `rgba(255, 255, 255, 0.08)`.
- **Tier 3 (Active Cells & Overlays):** `#21262D` bounded by `rgba(255, 255, 255, 0.16)`.
- **Drop Shadows:** Shadows are rarely used; when applied for floating inspection popovers, use an ultra-diffused, ambient cast: `0 8px 24px -4px rgba(0, 0, 0, 0.65)`.
- **Zero Glassmorphism:** No backdrop filters or translucent surfaces inside real-time render trees to prevent GPU overhead and eliminate visual noise.

## Shapes

The design system enforces a restrained `Soft` corner radius profile (`roundedness: 1`), conveying high-precision machined engineering:

- **Standard Elements (Buttons, Inputs, Metric Tiles):** `4px` (`0.25rem`). Retains an exact, industrial feel while softening screen corner fatigue.
- **Structural Containers (Viewports, Panels, Windows):** `8px` (`0.5rem`).
- **Pill Tags & Status Dots:** Fully rounded (`9999px`) reserved strictly for circular optical crosshairs, live stream health indicators, and micro state tags.

## Components

### Buttons & Trigger Controls
- **Primary Action:** Solid Emerald `#10B981` background, `#090B0E` bold typography, height 28px/32px, padding `0 12px`. Hover shifts to `#059669`.
- **Secondary Action:** Transparent background with `#21262D` fill on hover, hairline border `rgba(255, 255, 255, 0.08)`, text `#E6EDF3`.
- **Destructive/E-Stop:** Safety Crimson `#EF4444` outline and text, solid `#EF4444` background on confirmation state.

### Telemetry Value Tiles & Cards
- **Architecture:** Background `#0D1117`, border 1px `rgba(255, 255, 255, 0.08)`, internal padding `8px 12px`.
- **Header:** Upper-case `label-sm` in `#8B949E` with optional material dot indicator (e.g., Violet for ICs).
- **Value:** `headline-sm` in `JetBrains Mono`, tabular figures, pure white `#F0F6FC`.

### Optical Material Stream Badges (Chips)
- Compact pill-like or soft-rectangular tags with height 20px, font `label-sm`.
- Styled as semi-opaque fills (`color + 12% opacity`) with a 1px solid border of the material color and solid foreground text (e.g., PCB Substrate: `#10B981` text, `rgba(16, 185, 129, 0.12)` background, `rgba(16, 185, 129, 0.3)` border).

### Data Grids & Tabular Streams
- **Row Density:** Row height strictly 28px or 32px.
- **Dividers:** 1px horizontal lines at `rgba(255, 255, 255, 0.04)`.
- **Selection State:** Row background `#161B22` with a 2px left border accent matching the material or classification type.
- **Alignment:** Strings left-aligned; numerical measurements, timestamps, and confidence percentages right-aligned in `JetBrains Mono`.

### Input & Calibration Fields
- Height 28px, background `#090B0E`, border 1px `rgba(255, 255, 255, 0.12)`, text `#F0F6FC`, font `label-md`. Focus rings use a sharp 1px ring in Emerald (`#10B981`) with zero blur.