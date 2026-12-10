# Vedaang Chopra
### Applied AI / ML Research Engineer | M.S. CS (Machine Learning) @ Georgia Tech

[![Website](https://img.shields.io/badge/Website-vedaangchopra.live-2ea44f?style=for-the-badge&logo=google-chrome&logoColor=white)](https://vedaangchopra.live)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/vedaang-chopra/)
[![Email](https://img.shields.io/badge/Email-gatech.edu-c14438?style=for-the-badge)](mailto:vedaangchopra@gatech.edu)

This repo is the source of my personal site and blog, built with Pelican. Resume, projects and skills live at [vedaangchopra.live](https://vedaangchopra.live).

## About
5+ years of production ML, including Fortinet (SDE I to II, patent filed), now doing graduate research at Georgia Tech on agentic AI systems, execution-grounded evaluation and vision-language models. Graduating Dec 2026. Paper accepted at IEEE ICAIA 2026.

## Selected work
| Project | Description |
|:---|:---|
| **CAD code generation** | Frozen-LLM CadQuery generation with a bounded LangGraph repair loop and geometric verification (CORE Robotics Lab). |
| [**CERBERUS**](https://github.com/Vedaang-Chopra/CEREBRUS) | Vision-text alignment with Matryoshka embeddings and LoRA QA fine-tuning. |
| [**ARTEMIS**](https://github.com/Vedaang-Chopra/ARTEMIS) | Leakage-corrected VLM routing benchmark, including the negative results. |
| [**Malware Analysis**](https://github.com/Vedaang-Chopra/Malware_Analysis) | Memory forensics with ML for ransomware detection. |

## Run locally
```bash
pip install -r requirements.txt
pelican --autoreload --listen content
```

## Updating the interactive resume

The page at `/resume.html` is generated from `content/data/resume.yml`, which is generated from the fact bank. Do not edit the data file by hand.

1. Edit the fact bank (`profile_info/resume_fact_bank.yaml`). Display wording lives in `scripts/resume_curation.yml`; every number listed under a card's `proof` must exist in the fact bank or the sync fails.
2. Sync: `python scripts/sync_resume.py`. It reads the repo's private, gitignored `jobhunt-data/` folder (override with `--jobhunt-data` or `JOBHUNT_DATA`). This rewrites `content/data/resume.yml` and `scripts/banned_patterns.yml`, and copies the resume PDF into `content/resume/`.
3. Build and check: `pelican content -s pelicanconf.py -o /tmp/site && python scripts/check_claims.py /tmp/site`. The check fails on any banned pattern from the fact bank plus extra rules (personal Gmail, "published" ICAIA, GPA other than 3.8, and so on).
4. Commit `content/data/`, `content/resume/` and `scripts/`, then push to `main`.

## Site structure

| Page | Template | Data |
|:---|:---|:---|
| Home `/` | `home.html` | `RESUME.meta`, `threads`, featured `projects`, `training`, `experience` |
| Work `/projects.html` | `projects.html` | `RESUME.projects`, `training`, `tools` |
| Project `/projects/<id>.html` | `project_<id>.html` extends `project_base.html` | the project's `page:` block and its `cards` |
| Resume `/resume.html` | `resume.html` | all of `RESUME` |
| Writing `/writing.html`, posts | `index.html`, `article.html` | `content/writing/**` (Category, Tags, Summary, `Topic` = agents, training, vision, serving or security; optional `Project`, `Series` + `Series_index`). Each post can have a drawing in `writing_glyphs.html` |

Design tokens, layout and motion live in `themes/minimalist/static/css/style.css` and `static/js/site.js`. Every page sets a project hue with `data-hue` on `<body>`. Motion is off under `prefers-reduced-motion`.

To add a project page: add a `page:` block (hue, problem, idea, tldr_result, limits, confidence) to the project in `scripts/resume_curation.yml`, add `project_<id>.html` with its own hero figure (inline SVG, optional script in `static/js/hero/<id>.js`), and register `project_<id>` in `DIRECT_TEMPLATES` with `PROJECT_<ID>_SAVE_AS` in `pelicanconf.py`. Any new number goes in `facts_check` so the sync proves it exists in the fact bank.

The walkthrough on each project page is the older module in `themes/minimalist/static/js/vis/<id>.js`, which reads `content/data/visuals/<id>.json` and registers with `RSVis.mods['<id>'] = function (el, data, ctx)`; `static/js/hero/mount.js` mounts it.

## Colour schemes

`style.css` defines four: `white`, `mint`, `sepia` and `night` (`html[data-theme]`). The script at the top of `base.html` picks one before the first paint:
the reader's choice from the header menu, or the hour (mint 5 to 11, white 11 to 17, sepia 17 to 21, night after), or the system.
On a first visit, a dark system gets `night` and any other gets the hour. Use colour tokens only, so every page works in all four.
