"""コンテスト固有の PPO-EWMA エントリポイント。"""

# TODO: Rust環境とモデルの完成後、コンテスト固有の PPO-EWMA loop を実装する。

# 学習 seed の利用例（環境の途中状態は保存せず、新規 episode から再開する）:
# from ahcrl.training import TrainingSeedCursor
# cursor = TrainingSeedCursor(args.seed_start, args.seed_stride)
# if args.resume_dir is not None:
#     checkpoint = load_latest_training_checkpoint(...)
#     cursor = TrainingSeedCursor.from_checkpoint(
#         checkpoint, seed_start=args.seed_start, seed_stride=args.seed_stride
#     )
# env = RustVecEnv(..., args.num_envs,
#                  seed_start=cursor.allocate_block(args.num_envs),
#                  seed_stride=cursor.seed_stride)
# # rollout 間も同じ cursor を保持する。終了なしなら割り当てない。
# if result.done.any():
#     obs = env.reset_done(result.done, cursor.allocate_block(args.num_envs),
#                          cursor.seed_stride)
# save_training_checkpoint(..., extras={
#     'seed_cursor': cursor.state_dict(), ...
# })
# metrics['train/next_seed_start'] = cursor.next_seed_start
# init-checkpoint は重みのみ読み込み、cursor は seed_start から新規作成する。
