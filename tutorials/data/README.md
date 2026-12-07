# Public tutorial datasets

The `.h5ad` inputs of the six tutorials in [`tutorials/`](../) are public datasets in a common format
(expression matrix, public cell annotations, and for Visium HD sections the cell centroids in µm and
H&E features). They are hosted in the `tutorial_data/` subfolder of the public
[LingoCell Google Drive folder](https://drive.google.com/drive/folders/1Itu8ISP5why5iJ-7bTODcjHoY2ommVpR?usp=drive_link)
to keep the git repository lightweight.

The notebooks download a missing file automatically (`lingocell.hub.ensure_dataset`); to fetch all files
in advance run

```bash
python scripts/download_assets.py --data all --verify
```

or download them from Google Drive and place them in this directory (`tutorials/data/`). See the
[README](../../README.md) for the list of datasets and their public sources.
