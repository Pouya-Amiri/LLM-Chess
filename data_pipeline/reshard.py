import os
import time
import argparse
import chess
import pyarrow as pa
import pyarrow.parquet as pq
from concurrent.futures import ProcessPoolExecutor
from searchless_chess.src import bagz, constants

# =========================
# CONFIGURATION
# =========================
INPUT_DIR = "train"
OUTPUT_DIR = "train_sharded"
RECORDS_PER_SHARD = 2000000 
CODER_KEY = "action_value"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def compute_new_fen(data_chunk):
    """Worker function to calculate FENs in parallel."""
    board = chess.Board()
    results = []
    for fen, move_uci in data_chunk:
        try:
            board.set_fen(fen)
            board.push_uci(move_uci)
            results.append(board.fen())
        except Exception:
            results.append(None)
    return results

def global_reshard(num_cpus):
    input_files = sorted([f for f in os.listdir(INPUT_DIR) if f.endswith(".bag")])
    if not input_files:
        print(f"No .bag files found in {INPUT_DIR}")
        return

    schema = pa.schema([
        ("fen", pa.string()),
        ("move_uci", pa.string()),
        ("win_prob", pa.float32()),
        ("new_fen", pa.string()),
    ])

    start_time = time.time()
    current_shard_idx = 0
    batch_fen, batch_move, batch_win = [], [], []
    total_processed = 0

    print(f"Starting global resharding with {num_cpus} CPUs...")

    with ProcessPoolExecutor(max_workers=num_cpus) as executor:
        for file_count, filename in enumerate(input_files):
            file_path = os.path.join(INPUT_DIR, filename)
            try:
                reader = bagz.BagReader(file_path)
            except Exception as e:
                print(f"Error reading {filename}: {e}")
                continue

            for i in range(len(reader)):
                fen, move_uci, win_prob = constants.CODERS[CODER_KEY].decode(reader[i])
                batch_fen.append(fen)
                batch_move.append(move_uci)
                batch_win.append(win_prob)
                total_processed += 1

                # When buffer is full, process and write
                if len(batch_fen) >= RECORDS_PER_SHARD:
                    process_and_write(
                        executor, batch_fen, batch_move, batch_win, 
                        current_shard_idx, schema, num_cpus
                    )
                    batch_fen, batch_move, batch_win = [], [], []
                    current_shard_idx += 1

            if file_count % 10 == 0:
                elapsed = time.time() - start_time
                print(f"Files: {file_count}/{len(input_files)} | Records: {total_processed:,} | {total_processed/elapsed:.0f} r/s")

        # Final leftover records
        if batch_fen:
            process_and_write(executor, batch_fen, batch_move, batch_win, current_shard_idx, schema, num_cpus)

    print(f"COMPLETE. Total Time: {(time.time()-start_time)/3600:.2f} hours")

def process_and_write(executor, fens, moves, wins, idx, schema, num_cpus):
    """Splits the batch into chunks for parallel FEN calculation and writes to disk."""
    # Split the 2M records into smaller chunks for the worker processes
    chunk_size = len(fens) // num_cpus
    chunks = [list(zip(fens[i:i + chunk_size], moves[i:i + chunk_size])) 
              for i in range(0, len(fens), chunk_size)]
    
    # Map chunks to workers
    new_fens_nested = list(executor.map(compute_new_fen, chunks))
    new_fens = [item for sublist in new_fens_nested for item in sublist]

    shard_path = os.path.join(OUTPUT_DIR, f"shard-{idx:06d}.parquet")
    table = pa.Table.from_arrays([
        pa.array(fens),
        pa.array(moves),
        pa.array(wins),
        pa.array(new_fens[:len(fens)]) # Ensure alignment
    ], schema=schema)
    
    pq.write_table(table, shard_path, compression="zstd")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpus", type=int, default=4)
    args = parser.parse_args()
    global_reshard(args.cpus)