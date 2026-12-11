from concurrent.futures import ProcessPoolExecutor
from scale import run
if __name__=='__main__':
    sizes=list(range(6,51,2))
    specs=[(L,m,*orders) for L in sizes for m in (-5,-2)
           for orders in [(12,18,4),(18,28,6)]]
    with ProcessPoolExecutor(max_workers=4) as pool:
        from pathlib import Path
        data=Path(__file__).parent/"data"
        futures=[pool.submit(run,*spec) for spec in specs if not (data/("_".join(map(str,spec))+".json")).exists()]
        for job in futures: job.result()
