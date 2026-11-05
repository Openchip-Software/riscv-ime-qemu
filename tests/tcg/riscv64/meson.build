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
}

# Again with only lambda 1 and 2 supported; the argument tells the test.
tests += {
  'test-zvvmtls.c': {
    'test_name': 'test-zvvmtls-lambda',
    'qemu_args': ['-cpu', 'rv64,v=true,vlen=256,x-zvvm=true,zvvm-lambda=3'],
    'wrapper': [prog_run_with_args, '3', '--'],
  },
}

# Again with the all-ones fill for agnostic elements enabled.
tests += {
  'test-zvvmtls.c': {
    'test_name': 'test-zvvmtls-agnostic',
    'qemu_args': ['-cpu', 'rv64,v=true,vlen=256,x-zvvm=true,' +
                  'rvv_ta_all_1s=true,rvv_ma_all_1s=true'],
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
