subdir('system')

tests = []

# Multi arch tests
tests += tcg_tests['multiarch-linux-user']['tests']

tests += {
  'noexec.c': {},
  'test-aes.c': {'qemu_args': ['-cpu', 'rva23u64,zk=on']},
  'test-div.c': {},
  'test-fcvtmod.c': {
    'cflags': ['-march=rv64imafdc'],
    'qemu_args': ['-cpu', 'rva23u64'],
  },
  'test-noc.S': {
    'cflags': ['-nostdlib'],
    'qemu_args': ['-cpu', 'rv64,c=false'],
  },
  # vlm.v and vsm.v move ceil(vl/8) bytes: 256 at VLEN = 2048 with e8/m8.
  'test-vlm-vsm.c': {
    'cflags': ['-march=rv64gcv'],
    'qemu_args': ['-cpu', 'rv64,v=true,vlen=2048'],
  },
  # Full e8/m8 loads and stores: 2^16 elements at the largest VLEN.
  'test-vldst-vlmax.c': {
    'cflags': ['-march=rv64gcv'],
    'qemu_args': ['-cpu', 'rv64,v=true,vlen=65536'],
  },
  'test-zvvmtls.c': {
    'cflags': ['-march=rv64gcv'],
    'qemu_args': ['-cpu', 'rv64,v=true,vlen=256,x-zvvm=true'],
  },
  'test-zvvmm-int.c': {
    'cflags': ['-march=rv64gcv', '-Wno-unused-function'],
    'qemu_args': ['-cpu', 'rv64,v=true,vlen=256,x-zvvm=true'],
  },
  'test-zvvmm-fp.c': {
    'cflags': ['-march=rv64gcv', '-lm'],
    'qemu_args': ['-cpu', 'rv64,v=true,vlen=256,x-zvvm=true,zfbfmin=true,' +
                  'zvfbfa=true,x-zvfofp8min=true'],
  },
  'test-zvvmm-mx.c': {
    'cflags': ['-march=rv64gcv', '-lm', '-Wno-unused-function'],
    'qemu_args': ['-cpu', 'rv64,v=true,vlen=256,x-zvvm=true,zfbfmin=true,' +
                  'zvfbfa=true,x-zvvfmmmx=true'],
  },
  'test-zvvmm-illegal.c': {
    'cflags': ['-march=rv64gcv'],
    'qemu_args': ['-cpu', 'rv64,v=true,vlen=256,x-zvvm=true,x-zvvfmmmx=true'],
  },
  'test-zvvm-lambda.c': {
    'cflags': ['-march=rv64gcv'],
    'qemu_args': ['-cpu', 'rv64,v=true,vlen=256,x-zvvm=true'],
  },
}

# Again with only lambda 1 and 2 supported; the argument tells the test.
tests += {
  'test-zvvmtls.c': {
    'test_name': 'test-zvvmtls-lambda',
    'qemu_args': ['-cpu', 'rv64,v=true,vlen=256,x-zvvm=true,zvvm-lambda=3'],
    'wrapper': [prog_run_with_args, '3', '--'],
  },
}

# CPU realize must reject a zvvm-lambda mask that leaves an SEW up to ELEN
# with no permissible lambda at the configured VLEN, and name that SEW.
foreach r : [['256', '1', '8'], ['1024', '3', '8'], ['256', '4', '32'],
             ['128', '64', '8']]
  tests += {
    'test-zvvm-lambda.c': {
      'test_name': 'test-zvvm-lambda-reject-' + '-'.join(r),
      'qemu_args': ['-cpu', 'rv64,v=true,x-zvvm=true,vlen=' + r[0] +
                    ',zvvm-lambda=' + r[1]],
      'wrapper': [prog_run_and_expect_error,
                  'supports no lambda for SEW=' + r[2] + ' '],
    },
  }
endforeach

# Again with the all-ones fill for agnostic elements enabled.
tests += {
  'test-zvvmtls.c': {
    'test_name': 'test-zvvmtls-agnostic',
    'qemu_args': ['-cpu', 'rv64,v=true,vlen=256,x-zvvm=true,' +
                  'rvv_ta_all_1s=true,rvv_ma_all_1s=true'],
  },
}

# Again without Zvfbfa: the BF16 and OFP8 accumulators select their format
# with vtype.altfmt, which the IME types make writable on their own.
tests += {
  'test-zvvmm-fp.c': {
    'test_name': 'test-zvvmm-fp-nozvfbfa',
    'qemu_args': ['-cpu', 'rv64,v=true,vlen=256,x-zvvm=true,zfbfmin=true,' +
                  'zvfbfa=false,x-zvfofp8min=true'],
  },
}

tests += {
  'test-zvvmm-mx.c': {
    'test_name': 'test-zvvmm-mx-nozvfbfa',
    'qemu_args': ['-cpu', 'rv64,v=true,vlen=256,x-zvvm=true,zfbfmin=true,' +
                  'zvfbfa=false,x-zvvfmmmx=true'],
  },
}

# MXINT only (integer types, tile load/store and Zvvfmmmx; no FP type and
# no Zvfbfa): the I8 -> BF16 accumulator still needs vtype.altfmt.
tests += {
  'test-zvvmm-mx.c': {
    'test_name': 'test-zvvmm-mx-int',
    'qemu_args': ['-cpu', 'rv64,v=true,vlen=256,x-zvvmm=true,x-zvvmtls=true,' +
                  'x-zvvfmmmx=true,zvfbfa=false'],
    'wrapper': [prog_run_with_args, 'mxint', '--'],
  },
}

# Again at every other VLEN: the tile shape, the lambda of the block-size
# 16 cases and K change with VLEN.
foreach vlen : ['128', '512', '1024', '2048', '4096', '8192', '16384', '32768',
                '65536']
  tests += {
    'test-zvvmm-mx.c': {
      'test_name': 'test-zvvmm-mx-vlen' + vlen,
      'qemu_args': ['-cpu', 'rv64,v=true,x-zvvm=true,zfbfmin=true,' +
                    'zvfbfa=true,x-zvvfmmmx=true,vlen=' + vlen],
    },
  }
endforeach

# Each zvvm-rnd value, at VLEN 128 (the only VLEN with a lambda 1 F16 C
# group) and 256. The test selects its expected values from the argument.
foreach rnd : ['xct', 'rto', 'frm']
  foreach vlen : ['128', '256']
    tests += {
      'test-zvvmm-mx.c': {
        'test_name': 'test-zvvmm-mx-rnd-' + rnd + '-' + vlen,
        'qemu_args': ['-cpu', 'rv64,v=true,x-zvvm=true,zfbfmin=true,' +
                      'zvfbfa=true,x-zvvfmmmx=true,vlen=' + vlen +
                      ',zvvm-rnd=' + rnd],
        'wrapper': [prog_run_with_args, 'rnd=' + rnd, '--'],
      },
    }
  endforeach
endforeach

# test-zvvmm-fp again at every other VLEN. The VLEN 65536 run takes about
# two minutes, more than the default timeout.
foreach vlen : ['128', '512', '1024', '2048', '4096', '8192', '16384', '32768',
                '65536']
  tests += {
    'test-zvvmm-fp.c': {
      'test_name': 'test-zvvmm-fp-vlen' + vlen,
      'qemu_args': ['-cpu', 'rv64,v=true,x-zvvm=true,zfbfmin=true,' +
                    'zvfbfa=true,x-zvfofp8min=true,vlen=' + vlen],
      'timeout': 600,
    },
  }
endforeach

# test-zvvmm-fp for each zvvm-rnd value at VLEN 128 and 256.
foreach rnd : ['xct', 'rto', 'frm']
  foreach vlen : ['128', '256']
    tests += {
      'test-zvvmm-fp.c': {
        'test_name': 'test-zvvmm-fp-rnd-' + rnd + '-' + vlen,
        'qemu_args': ['-cpu', 'rv64,v=true,x-zvvm=true,zfbfmin=true,' +
                      'zvfbfa=true,x-zvfofp8min=true,vlen=' + vlen +
                      ',zvvm-rnd=' + rnd],
        'wrapper': [prog_run_with_args, 'rnd=' + rnd, '--'],
      },
    }
  endforeach
endforeach

tests += {
  'test-vlm-vsm.c': {
    'test_name': 'test-vlm-vsm-16384',
    'qemu_args': ['-cpu', 'rv64,v=true,vlen=16384'],
  },
}

tests += {
  'test-vldst-vlmax.c': {
    'test_name': 'test-vldst-vlmax-4096',
    'qemu_args': ['-cpu', 'rv64,v=true,vlen=4096'],
  },
}

if 'qemu-riscv64' in emulators
  tcg_tests += {
    'riscv64-linux-user': {
      'cc': 'riscv64-linux-gnu-gcc',
      'cc_alt': ['riscv64-redhat-linux-gnu-gcc'],
      'cc_dockerfile': 'debian-all-test-cross',
      'folder': 'riscv64',
      'gdb_arch': 'riscv64',
      'qemu': emulators['qemu-riscv64'],
      'tests': tests,
    }
  }
endif
