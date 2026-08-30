# data/

Bind-mounted into the container as `/workspace/data` (see
`docker-compose.yml` / `.env`'s `HOST_DATA_DIR`). Nothing under this folder
is committed to version control except this file — see `.gitignore`.

Place the SIRST-V2 dataset here:

```
data/SIRST-V2/
├── images/
├── annotations/          # Pascal-VOC XML, one per image
└── splits/
    ├── trainval_full.txt
    └── test_full.txt
```

```bash
git clone https://github.com/YimianDai/open-sirst-v2.git data/SIRST-V2
```

Then run (see the root [README.md](../README.md) sections 8-9):

```bash
make prepare-splits   # generates data/SIRST-V2/splits/hpo/{train_hpo,val_hpo}.txt
make audit            # required before training
```
