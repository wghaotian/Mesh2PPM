from torch.utils.data import DataLoader
import tqdm
from src.dataset import SonicomDataOnTheFly
# import bpy

def main():
    dataset = SonicomDataOnTheFly()
    data = DataLoader(dataset, batch_size=1, shuffle=False)

    for i, d in enumerate(tqdm.tqdm(data)):
        continue


if __name__ == '__main__':
    main()

# from src.dataset import SonicomDataOnTheFly

# dataset = SonicomDataOnTheFly()
