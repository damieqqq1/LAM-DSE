clock_list = ["1GHz", "1.5GHz", "2GHz", "2.5GHz", "3GHz"]
pipeline_width_range = list(range(5, 11))
fetch_buffer_sizes = [16, 32]
fetch_queue_sizes = list(range(8, 52, 4))
bp_types = ["BiModeBP", "TournamentBP"]
global_predictor_sizes = [2048, 4096, 8192]
choice_predictor_sizes = [2048, 4096, 8192]
ras_sizes = list(range(16, 42, 2))
btb_sizes = [1024, 2048, 4096]
rob_sizes = list(range(32, 272, 16))
int_reg_nums = list(range(64, 264, 8))
float_reg_nums = list(range(64, 264, 8))
iq_sizes = list(range(16, 88, 8))
lq_sizes = list(range(20, 52, 4))
sq_sizes = list(range(20, 52, 4))
intALUs = list(range(3, 9))
intMultDivs = list(range(1, 5))
fpALUs = list(range(1, 5))
fpMultDivs = list(range(1, 5))
cacheline_list = [32, 64]
l1i_size_list = ["64kB", "128kB", "256kB"]
l1i_assoc_list = [4, 8]
l1d_size_list = ["64kB", "128kB", "256kB"]
l1d_assoc_list = [4, 8]
l2_size_list = ["512kB", "1024kB"]
l2_assoc_list = [4, 8]

def get_design_space_config():
    """
    定义完整的设计空间参数范围。
    注意：Key 的顺序和内容必须与 _04_create_dataset.py 中的处理逻辑一致，
    以确保生成的向量与训练数据的特征对齐。
    """
    design_space = {
        "cpu-clock": ["1GHz", "1.5GHz", "2GHz", "2.5GHz", "3GHz"],#3——>5
        "pipelineWidth": [4, 6, 8],          
        "fetchBufferSize": [16],
        "fetchQueueSize": [32],
        "branchPred_type": ["BiModeBP", "TournamentBP"],
        "branchPred_choicePredictorSize": [2048, 4096, 8192],
        "branchPred_globalPredictorSize": [2048, 4096, 8192],
        "branchPred_ras_numEntries": [32],
        "branchPred_btb_numEntries": [1024, 2048, 4096],
        "numROBEntries": [32, 64, 96, 128, 160],
        "numPhysIntRegs": [256],
        "numPhysFloatRegs": [256],
        "numIQEntries": [32, 48, 64],
        "LQEntries": [20, 36, 52],#
        "SQEntries": [20, 36, 52],#
        "IntALU": [4, 6, 8],
        "IntMultDiv": [1, 2, 4],
        "FpALU": [2, 4],#
        "FpMultDiv": [2, 4],#
        "cacheline_size": [64],
        "l1i_size": ["64kB", "128kB", "256kB"],#
        "l1i_assoc": [4],
        "l1d_size": ["64kB", "128kB", "256kB"],#
        "l1d_assoc": [4],
        "l2_size": ["512kB", "1024kB"],#3->2
        "l2_assoc": [8]
    }
    return design_space