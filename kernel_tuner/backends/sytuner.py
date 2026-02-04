"""Backend for tuning Python callables with Kernel Tuner.

This backend allows Kernel Tuner to optimize any Python callable that takes
tunable parameters as keyword arguments and returns a timing value (lower is better).
"""

import platform
from numpy import mean

from kernel_tuner.backends.backend import Backend
from kernel_tuner.observers.observer import BenchmarkObserver


class TimeObserver(BenchmarkObserver):
    """BenchmarkObserver subclass for registering the execution time."""

    def __init__(self, dev):
        self.dev = dev
        self.times = []

    def after_finish(self):
        self.times.append(self.dev.last_time)

    def get_results(self):
        results = {'time': mean(self.times), 'times': self.times.copy()}
        self.times = []
        return results


class SyTunerFunctions(Backend):
    """Backend for tuning Python callables.
    
    This backend allows Kernel Tuner to use its optimization strategies
    to tune any Python callable. The callable should accept tunable parameters
    as keyword arguments and return a timing value (float, lower is better).
    
    Usage:
        def my_tune_func(**params):
            # Run your kernel/function with these parameters
            return execution_time_ms
        
        results, env = kernel_tuner.tune_kernel(
            "my_kernel",
            None,  # No kernel source needed
            [],    # No problem size needed
            [my_tune_func],  # Pass callable in arguments
            tune_params,
            lang='SyTuner',
        )
    """
    units = {}

    def __init__(self, iterations=7, compiler_options=None):
        self.iterations = iterations
        self.compiler_options = compiler_options
        self.observers = [TimeObserver(self)]
        self.name = platform.processor()
        self.max_threads = 1024
        self.last_time = None
        self.tune_func = None
        
        # Extract tune_func from compiler_options if provided
        if compiler_options and 'tune_func' in compiler_options:
            self.tune_func = compiler_options['tune_func']

        # Set environment info
        env = dict()
        env["iterations"] = self.iterations
        env["device_name"] = self.name
        self.env = env

    def ready_argument_list(self, arguments):
        """Extract the tune function from arguments."""
        arglist = super().ready_argument_list(arguments)
        if arglist and len(arglist) > 0 and callable(arglist[0]):
            self.tune_func = arglist[0]
        return arglist
    
    def compile(self, kernel_instance):
        """Store the kernel instance for later use and return a dummy value."""
        super().compile(kernel_instance)
        # Store the current params for use in run_kernel
        self._current_params = dict(kernel_instance.params)
        return "callable"
    
    def start_event(self):
        return super().start_event()
    
    def stop_event(self):
        return super().stop_event()
    
    def kernel_finished(self):
        super().kernel_finished()
        return True
    
    def synchronize(self):
        return super().synchronize()
    
    def run_kernel(self, func, gpu_args=None, threads=None, grid=None, stream=None):
        """Execute the tune function and record timing."""
        if self.tune_func is None:
            raise RuntimeError("No tune function provided. Pass the callable in arguments[0].")
        
        # Get the current parameters stored during compile
        params = getattr(self, '_current_params', {})
        
        # Call the tune function with current parameters
        try:
            result = self.tune_func(**params)
            # Store the result as the last time
            if isinstance(result, (int, float)) and result != float('inf'):
                self.last_time = float(result)
            else:
                # If result is inf or error, mark as failed
                self.last_time = float('inf')
        except Exception as e:
            print(f"SyTuner backend: tune function raised exception: {e}")
            self.last_time = float('inf')
    
    def memset(self, allocation, value, size):
        return super().memset(allocation, value, size)
    
    def memcpy_dtoh(self, dest, src):
        return super().memcpy_dtoh(dest, src)
    
    def memcpy_htod(self, dest, src):
        return super().memcpy_htod(dest, src)

    def refresh_memory(self, device_memory, host_arguments, should_sync):
        """No-op for SyTuner backend as it doesn't manage memory."""
        pass
    
    def get_environment(self):
        """Return environment information."""
        return self.env
