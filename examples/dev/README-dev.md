### Dev environment: test HeGM from a local build

This directory contains **developer-only** examples that install HeGM from a
*locally built* wheel instead of pulling it from PyPI. Production examples
remain in `examples/dra` and use a clean `pip install hegm` from PyPI.

#### 1. Build the wheel on the dev node

On the node where you run the dev pods:

```bash
cd /home/ubuntu/projects/HeGM
python -m pip install --upgrade build
python -m build
ls dist/
# -> hegm-0.2.3-py3-none-any.whl (and a .tar.gz sdist)
```

The dev manifests assume this repo lives at
`/home/ubuntu/projects/HeGM` on the node and will mount
`/home/ubuntu/projects/HeGM/dist` into the container at `/dist`.

If your path is different, edit:

- `examples/dev/training-pod-dev.yaml`
- `examples/dev/restore-pod-dev.yaml`

and update the `hostPath.path` under the `hegm-dist` volume accordingly.

#### 2. Launch a dev training pod

```bash
kubectl apply -f examples/dra/ns.yaml
kubectl apply -f examples/dra/storage.yaml
kubectl apply -f examples/dra/resource-claim.yaml
kubectl apply -f examples/dra/training-script-2.yaml

kubectl apply -f examples/dev/training-pod-dev.yaml
```

Inside the pod, the container will run:

```bash
pip install /dist/hegm-*.whl transformers==4.18.0
hegm-launcher --debug python -u /workspace/train.py
```

so you are testing the exact wheel built from your working tree.

#### 3. Checkpoint and restore (dev)

Checkpoint the dev pod using your CRIU / CRI-O pipeline, producing a tarball
such as:

```text
/var/lib/kubelet/checkpoints/checkpoint-hegm-train-dev_hegm-demo-trainer-YYYY-MM-DDTHH:MM:SS+TZ.tar
```

Update `examples/dev/restore-pod-dev.yaml`:

- Set `checkpoint-restore.crio.io/trainer` to the path of that tarball.

Then:

```bash
kubectl delete pod hegm-train-dev -n hegm-demo
kubectl apply -f examples/dev/restore-pod-dev.yaml
```

The restore pod will again install HeGM from `/dist/hegm-*.whl`, so you
can iterate on local code changes, rebuild, and re-test without touching
the PyPI package or the production examples.

