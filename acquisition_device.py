"""USB8 SDK connection helpers used by the online acquisition worker."""
import queue
import threading
import time

def bounded_call(function, timeout, description):
    """SDK start/close methods contain unbounded waits; bound our caller's wait."""
    result = queue.Queue()

    def invoke():
        try:
            result.put((True, function()))
        except BaseException as exc:
            result.put((False, exc))

    threading.Thread(target=invoke, daemon=True).start()
    try:
        success, value = result.get(timeout=timeout)
    except queue.Empty:
        raise TimeoutError(f"Timed out during {description}; aborting this operation") from None
    if not success:
        raise value
    return value


def connect_real(args):
    from eConEXG import iRecorder
    recorder = iRecorder(dev_type=args.device_type)
    try:
        recorder.set_frequency(args.fs)
        recorder.find_devs()
        until = time.perf_counter() + args.connect_timeout
        seen = []
        while time.perf_counter() < until:
            seen.extend(name for name in recorder.get_devs() if name not in seen)
            matches = [name for name in seen if args.device_name is None or name == args.device_name]
            if matches:
                if len(matches) > 1 and args.device_name is None:
                    raise RuntimeError(f"Multiple amplifiers found {matches}; use --device-name")
                name = matches[0]
                print(f"Connecting {name} ({args.device_type}, {args.fs} Hz)", flush=True)
                bounded_call(lambda: recorder.connect_device(name), args.connect_timeout, "device connection")
                info = recorder.get_dev_info()
                if info.get("fs") != args.fs:
                    raise RuntimeError(f"SDK selected Fs={info.get('fs')}, requested {args.fs}")
                return recorder
            time.sleep(0.05)
        raise RuntimeError(f"No matching USB amplifier found. Devices seen: {seen}")
    except BaseException:
        try:
            bounded_call(recorder.close_dev, 8, "connection cleanup")
            finish = getattr(recorder, "_iRecorder__finish_search", None)
            if finish:
                bounded_call(finish, 3, "search cleanup")
        except Exception:
            pass
        raise
