# Home hero

The first screen of ambarutkarsh.com: his name in large letters behind him, "12+ years building products that make
customers stay.", the industries one after another, Dublin with its skyline, one button.

| Path | What it is |
| --- | --- |
| `install/` | New files for the site: `src/site/hero/` and a test. |
| `changes.patch` | The edits to `Hero.tsx`, `site.css`, `opening/screen.ts` and `AGENTS.md`. Made against Lovable commit `293b50b`. |

The source of the live site is a Lovable project, not this repository. Installing means bringing both into that project,
in a draft first:

```bash
cp -R home-hero/install/. /path/to/the/project/
```

```bash
git apply /path/to/home-hero/changes.patch
```

To change the industries, edit the list in `src/site/hero/Industries.tsx`. The sentence for screen readers follows it.

**Way back:** in Lovable, History, the version before this one, Revert, Publish.
