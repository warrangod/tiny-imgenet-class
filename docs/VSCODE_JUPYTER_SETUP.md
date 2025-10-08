# Using Jupyter in VS Code

You have two options to use Jupyter with your Docker container in VS Code:

## Option 1: Connect to Remote Jupyter Server (Recommended)

### Step 1: Install VS Code Extension
1. Open VS Code
2. Install the **Jupyter** extension (Microsoft)
   - Press `Ctrl+Shift+X`
   - Search for "Jupyter"
   - Install the official Microsoft Jupyter extension

### Step 2: Connect to Jupyter Server
1. Create or open a `.ipynb` file in VS Code
   - In your project: `notebooks/eda.ipynb`

2. Click on "Select Kernel" in the top-right corner

3. Choose "Existing Jupyter Server"

4. Enter the Jupyter server URL:
   ```
   http://localhost:8888
   ```

5. Give it a display name (e.g., "Tiny ImageNet Docker")

6. VS Code will connect to your Docker Jupyter server!

### Step 3: Start Working
- You can now create and run notebooks directly in VS Code
- All code runs inside the Docker container with GPU access
- Files are saved to `./notebooks/` directory

---

## Option 2: Use VS Code's Dev Containers Extension

### Step 1: Install Extension
1. Install **Dev Containers** extension (Microsoft)

### Step 2: Attach to Running Container
1. Press `Ctrl+Shift+P`
2. Type "Dev Containers: Attach to Running Container"
3. Select `tiny-imagenet-dev`

4. This opens a new VS Code window connected to the container

### Step 3: Open Workspace
1. In the new window: File → Open Folder
2. Navigate to `/app`
3. Now you're working directly inside the container!

### Step 4: Use Jupyter
1. Install Jupyter extension in the container (if needed)
2. Create/open `.ipynb` files
3. Select the Python interpreter: `/app/.venv/bin/python`

---

## Option 3: Quick Test in Browser

If you just want to test quickly:

```bash
# Open in browser
http://localhost:8888
```

Create a new notebook and test:

```python
import tensorflow as tf
print("TensorFlow version:", tf.__version__)
print("GPU Available:", tf.config.list_physical_devices('GPU'))

# Test dataset loading
from datasets import load_dataset
dataset = load_dataset("zh-plus/tiny-imagenet", split='train')
print(f"Dataset size: {len(dataset)}")
```

---

## Quick Start Notebook Template

Create `notebooks/test_setup.ipynb` with:

```python
# Cell 1: Verify Environment
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from datasets import load_dataset

print(f"TensorFlow: {tf.__version__}")
print(f"GPU: {tf.config.list_physical_devices('GPU')}")
print(f"NumPy: {np.__version__}")

# Cell 2: Load Dataset
dataset = load_dataset("zh-plus/tiny-imagenet")
print(f"Train: {len(dataset['train'])} samples")
print(f"Valid: {len(dataset['valid'])} samples")

# Cell 3: Visualize Sample
sample = dataset['train'][0]
plt.imshow(sample['image'])
plt.title(f"Label: {sample['label']}")
plt.axis('off')
plt.show()

# Cell 4: Test TensorFlow Dataset
import sys
sys.path.append('/app')
from src.data.tfrecord_creator import TinyImageNetTFDataset

tf_creator = TinyImageNetTFDataset(data_dir="./data", batch_size=32)
train_ds, val_ds = tf_creator.create_datasets()

# Get a batch
for images, labels in train_ds.take(1):
    print(f"Batch shape: {images.shape}")
    print(f"Labels shape: {labels.shape}")
    print(f"Image range: [{tf.reduce_min(images):.3f}, {tf.reduce_max(images):.3f}]")
```

---

## Troubleshooting

### Can't Connect to Jupyter Server?
```bash
# Check if container is running
docker compose ps

# Check Jupyter logs
docker compose logs tiny-imagenet-trainer

# Restart container
docker compose restart
```

### Port Already in Use?
```bash
# Check what's using port 8888
sudo lsof -i :8888

# Change port in docker-compose.yml
# ports:
#   - "8889:8888"  # Use 8889 instead
```

### Kernel Keeps Dying?
```bash
# Check container resources
docker stats tiny-imagenet-dev

# Check logs
docker exec tiny-imagenet-dev tail -50 /root/.jupyter/jupyter_notebook.log
```

### Need to Install Additional Packages?
```bash
# Enter container
docker exec -it tiny-imagenet-dev bash

# Install with uv
uv pip install package-name

# Or add to pyproject.toml and rebuild
docker compose build
docker compose up -d
```

---

## Tips

1. **Save your work**: Notebooks in `./notebooks/` are persisted on your host machine

2. **GPU Memory**: Monitor GPU usage with:
   ```bash
   nvidia-smi
   ```

3. **TensorBoard**: Start it in a notebook cell:
   ```python
   %load_ext tensorboard
   %tensorboard --logdir ./logs
   ```

4. **Hot Reload**: Changes to `.py` files in `./src/` are immediately available:
   ```python
   %load_ext autoreload
   %autoreload 2
   ```

---

## Recommended VS Code Settings

Add to `.vscode/settings.json`:

```json
{
  "jupyter.jupyterServerType": "remote",
  "python.defaultInterpreterPath": "/app/.venv/bin/python",
  "python.terminal.activateEnvironment": true,
  "files.watcherExclude": {
    "**/data/**": true,
    "**/logs/**": true,
    "**/.venv/**": true
  }
}
```

Happy coding! 🚀
