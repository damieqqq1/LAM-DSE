import argparse

def get_range(start, end, step):
    if step == 0:
        raise ValueError("Step interval cannot be zero.")
    final_list = []
    adjusted_end = end + (1 if step > 0 else -1)
    for i in range(start, adjusted_end, step):
        final_list.append(i)
    if step > 0 and final_list and final_list[-1] > end:
        final_list.pop()
    elif step < 0 and final_list and final_list[-1] < end:
        final_list.pop()
    return final_list


def pipeline_width(value):
    ivalue = int(value)
    if ivalue not in get_range(1,12,1):
        raise argparse.ArgumentTypeError(f"--value is not supported. You entered {value}.")
    return ivalue

def fetch_buffer(value):
    ivalue = int(value)
    if ivalue not in [16,32]:
        raise argparse.ArgumentTypeError(f"--value is not supported. You entered {value}.")
    return ivalue

def fetch_queue(value):
    ivalue = int(value)
    if ivalue not in get_range(8,52,4):
        raise argparse.ArgumentTypeError(f"--value is not supported. You entered {value}.")
    return ivalue

def Global_predictor_size(value):
    ivalue = int(value)
    if ivalue not in [2048,4096,8192]:
        raise argparse.ArgumentTypeError(f"--value is not supported. You entered {value}.")
    return ivalue

def RAS_size(value):
    ivalue = int(value)
    if ivalue not in get_range(16,42,2):
        raise argparse.ArgumentTypeError(f"--value is not supported. You entered {value}.")
    return ivalue

def BTB_size(value):
    ivalue = int(value)
    if ivalue not in [1024,2048,4096,8192]:
        raise argparse.ArgumentTypeError(f"--value is not supported. You entered {value}.")
    return ivalue

def ROB_size(value):
    ivalue = int(value)
    if ivalue not in get_range(32,272,16):
        raise argparse.ArgumentTypeError(f"--value is not supported. You entered {value}.")
    return ivalue

def int_phy_reg_num(value):
    ivalue = int(value)
    if ivalue not in get_range(64,264,8):
        raise argparse.ArgumentTypeError(f"--value is not supported. You entered {value}.")
    return ivalue

def float_phy_reg_num(value):
    ivalue = int(value)
    if ivalue not in get_range(64,264,8):
        raise argparse.ArgumentTypeError(f"--value is not supported. You entered {value}.")
    return ivalue

def inst_queue_size(value):
    ivalue = int(value)
    if ivalue not in get_range(16,88,8):
        raise argparse.ArgumentTypeError(f"--value is not supported. You entered {value}.")
    return ivalue

def load_queue_size(value):
    ivalue = int(value)
    # ✅ [修复] Run_Gem5 使用 [16, 32, 64]
    # 原范围 (20, 52) 导致 16 和 64 报错。
    # 修改为支持 16 到 64，步长设为 4 或 16 均可，这里放宽范围。
    if ivalue not in get_range(16, 80, 4):
        raise argparse.ArgumentTypeError(f"--value is not supported. You entered {value}.")
    return ivalue

def store_queue_size(value):
    ivalue = int(value)
    # ✅ [修复] 同上，Run_Gem5 使用 [16, 32, 64]
    if ivalue not in get_range(16, 80, 4):
        raise argparse.ArgumentTypeError(f"--value is not supported. You entered {value}.")
    return ivalue

def branch_predictor(value):
    svalue = str(value)
    # if svalue not in ["LocalBP", "BiModeBP", "TournamentBP"] the template of localBP for Mcpat is different from others
    if svalue not in ["BiModeBP", "TournamentBP"]:
        raise argparse.ArgumentTypeError(f"--value is not supported. You entered {value}.")
    return svalue

def intAlu_num(value):
    ivalue = int(value)
    if ivalue not in get_range(3,9,1):
        raise argparse.ArgumentTypeError(f"--value is not supported. You entered {value}.")
    return ivalue

def intMultDiv_num(value):
    ivalue = int(value)
    if ivalue not in get_range(1,5,1):
        raise argparse.ArgumentTypeError(f"--value is not supported. You entered {value}.")
    return ivalue
    
def fpAlu_num(value):
    ivalue = int(value)
    if ivalue not in get_range(1,5,1):
        raise argparse.ArgumentTypeError(f"--value is not supported. You entered {value}.")
    return ivalue

def fpMultDiv_num(value):
    ivalue = int(value)
    if ivalue not in get_range(1,5,1):
        raise argparse.ArgumentTypeError(f"--value is not supported. You entered {value}.")
    return ivalue

def l2_mshrs_num(value):
    ivalue = int(value)
    if ivalue not in [16, 32, 64, 128]:
        raise argparse.ArgumentTypeError(f"--l2_mshrs is not supported. You entered {value}.")
    return ivalue

def l2_tgts_per_mshr_num(value):
    ivalue = int(value)
    if ivalue not in [1, 4, 8, 12]:
        raise argparse.ArgumentTypeError(f"--l2_tgts_per_mshr is not supported. You entered {value}.")
    return ivalue

def l2_data_latency_num(value):
    ivalue = int(value)
    if ivalue not in [5, 10, 15, 20]:
        raise argparse.ArgumentTypeError(f"--l2_data_latency is not supported. You entered {value}.")
    return ivalue

def l2_tag_latency_num(value):
    ivalue = int(value)
    if ivalue not in [5, 10, 15, 20]:
        raise argparse.ArgumentTypeError(f"--l2_tag_latency is not supported. You entered {value}.")
    return ivalue

def l2_write_buffers_num(value):
    ivalue = int(value)
    if ivalue not in [4, 8, 12, 16]:
        raise argparse.ArgumentTypeError(f"--l2_write_buffers is not supported. You entered {value}.")
    return ivalue

def l2_sequential_access_bool(value):
    s = str(value).lower()
    if s not in ["true", "false"]:
        raise argparse.ArgumentTypeError(f"--l2_sequential_access must be True or False. You entered {value}.")
    return s == "true"

# def cacheline_size(value):
#     ivalue = int(value)
#     if ivalue not in [32, 64]:
#         raise argparse.ArgumentTypeError(f"--value is not supported. You entered {value}.")
#     return ivalue

# def l1i_size(value):
#     valid = ["16kB", "32kB", "64kB"]
#     if value not in valid:
#         raise argparse.ArgumentTypeError(f"--value is not supported. You entered {value}.")
#     return value

# def l1i_assoc(value):
#     ivalue = int(value)
#     if ivalue not in [2, 4]:
#         raise argparse.ArgumentTypeError(f"--value is not supported. You entered {value}.")
#     return ivalue

# def l1d_size(value):
#     valid = ["16kB", "32kB", "64kB"]
#     if value not in valid:
#         raise argparse.ArgumentTypeError(f"--value is not supported. You entered {value}.")
#     return value

# def l1d_assoc(value):
#     ivalue = int(value)
#     if ivalue not in [2, 4]:
#         raise argparse.ArgumentTypeError(f"--value is not supported. You entered {value}.")
#     return ivalue

# def l2_size(value):
#     valid = ["128kB", "256kB"]
#     if value not in valid:
#         raise argparse.ArgumentTypeError(f"--value is not supported. You entered {value}.")
#     return value

# def l2_assoc(value):
#     ivalue = int(value)
#     if ivalue not in [2, 4]:
#         raise argparse.ArgumentTypeError(f"--value is not supported. You entered {value}.")
#     return ivalue
# ***********************************************************************************************************************************

def get_parser():
    parser = argparse.ArgumentParser()

    parser.add_argument("-b", "--benchmark", type=str, default="", help="The SPEC benchmark to be loaded.")
    parser.add_argument("--benchmark_stdout", type=str, default="", help="Absolute path for stdout redirection for the benchmark.")
    parser.add_argument("--benchmark_stderr", type=str, default="", help="Absolute path for stderr redirection for the benchmark.")
    # pipline_width
    parser.add_argument("--fetchWidth", type=pipeline_width, default=8, help="fetch width.")
    parser.add_argument("--decodeWidth", type=pipeline_width, default=8, help="decode width.")
    parser.add_argument("--renameWidth", type=pipeline_width, default=8, help="rename width.")
    parser.add_argument("--dispatchWidth", type=pipeline_width, default=8, help="dispatch width.")
    parser.add_argument("--issueWidth", type=pipeline_width, default=8, help="issue width.")
    parser.add_argument("--wbWidth", type=pipeline_width, default=8, help="write back width.")
    parser.add_argument("--commitWidth", type=pipeline_width, default=8, help="commit width.")
    # fetchBufferSize
    parser.add_argument("--fetchBufferSize", type=fetch_buffer, default=64, help="fetch buffer size.")
    # fetchQueueSize
    parser.add_argument("--fetchQueueSize", type=fetch_queue, default=32, help="fetch queue size.")
    # Branch Predictor
    parser.add_argument("--branchPred_type", type=branch_predictor, default="BiModeBP", help="Branch Predictor.")
    # choicePredictorSize
    parser.add_argument("--branchPred_choicePredictorSize", type=Global_predictor_size, default=8192, help="choice predictor size.")
    # globalPredictorSize
    parser.add_argument("--branchPred_globalPredictorSize", type=Global_predictor_size, default=8192, help="global predictor size.")
    # ReturnAddrStack
    parser.add_argument("--branchPred_ras_numEntries", type=RAS_size, default=16, help="Return Address Stack size.")
    # Branch Table Buffer
    parser.add_argument("--branchPred_btb_numEntries", type=BTB_size, default=4096, help="Branch Table Buffer size.")
    # Reorder buffer
    parser.add_argument("--numROBEntries", type=ROB_size, default=192, help="reorder buffer entries.")
    # numPhysIntRegs
    parser.add_argument("--numPhysIntRegs", type=int_phy_reg_num, default=256, help="number of physical integer registers.")
    # numPhysFloatRegs
    parser.add_argument("--numPhysFloatRegs", type=float_phy_reg_num, default=256, help="number of physical floating-point registers.")
    # numIQEntries
    parser.add_argument("--numIQEntries", type=inst_queue_size, default=64, help="number of instruction queue entries.")
    # LQEntries
    parser.add_argument("--LQEntries", type=load_queue_size, default=32, help="number of load queue entries.")
    # SQEntries
    parser.add_argument("--SQEntries", type=store_queue_size, default=32, help="number of load queue entries.")
    # IntALU ********* fupool
    parser.add_argument("--IntALU", type=intAlu_num, default=6, help="number of integer ALUs.")
    # IntMultDiv ********* fupool
    parser.add_argument("--IntMultDiv", type=intMultDiv_num, default=2, help="number of integer multipliers and dividers.")
    # FpALU ********* fupool
    parser.add_argument("--FpALU", type=fpAlu_num, default=4, help="number of floating-point ALUs.")
    # FpMultDiv ********* fupool
    parser.add_argument("--FpMultDiv", type=fpMultDiv_num, default=2, help="number of floating-point multipliers and dividers.")

    parser.add_argument("--l2_mshrs", type=int, default=20)
    parser.add_argument("--l2_tgts_per_mshr", type=int, default=12)
    parser.add_argument("--l2_data_latency", type=int, default=20)
    parser.add_argument("--l2_tag_latency", type=int, default=20)
    parser.add_argument("--l2_write_buffers", type=int, default=8)
    parser.add_argument("--l2_sequential_access", type=lambda x: (str(x).lower()=='true'), default=False)

    # parser.add_argument("--cacheline_size", type=cacheline_size, default=64, help="Cache line size.")
    # parser.add_argument("--l1i_size", type=l1i_size, default="32kB", help="L1 instruction cache size.")
    # parser.add_argument("--l1i_assoc", type=l1i_assoc, default=2, help="L1 instruction cache associativity.")
    # parser.add_argument("--l1d_size", type=l1d_size, default="32kB", help="L1 data cache size.")
    # parser.add_argument("--l1d_assoc", type=l1d_assoc, default=2, help="L1 data cache associativity.")
    # parser.add_argument("--l2_size", type=l2_size, default="256kB", help="L2 cache size.")
    # parser.add_argument("--l2_assoc", type=l2_assoc, default=2, help="L2 cache associativity.")

    return parser