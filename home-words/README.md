# Home words

The second round on the home page: a smaller two-line headline, one example from each company (Snapdeal, Hungama,
Shine.com, AIA Malaysia, Star Health) in place of the five moments, new words in the opening, and new text for search
engines. The digital contribution (74.01% to 80.75%) and the Snapdeal figure (about €739K) are the same everywhere.

`changes.patch` holds every edit and the new files. It was made against Lovable commit `f9315e2`. The source of the live
site is a Lovable project, not this repository, so installing means applying it there, in a draft first:

```bash
patch -p1 < /path/to/home-words/changes.patch
```

The words of the five examples are in `src/site/moments.ts`. The figures on the Work page are in `src/site/figures.ts`.

**Way back:** in Lovable, History, the version before this one, Revert, Publish.
