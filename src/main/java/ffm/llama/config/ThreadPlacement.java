package ffm.llama.config;

import java.util.Set;

/**
 * Where and how the CPU threads of a context run. Each context then keeps its own threads until it is closed.
 * The thread that generates text takes part in the work, so it moves to the same cores and stays there.
 *
 * @param cores    Numbers of the CPU cores to use, from 0 to 511. Empty leaves the choice to the operating system
 * @param pinned   Keep each thread on one core instead of letting it move between them
 * @param priority Priority of the threads. The operating system may refuse a raised one
 * @param polling  How long an idle thread stays awake for the next piece of work, from 0 (sleep at once) to 100
 */
public record ThreadPlacement(Set<Integer> cores, boolean pinned, Priority priority, int polling) {
    
    /** Thread priority, in the order of ggml_sched_priority */
    public enum Priority {
        LOW, NORMAL, MEDIUM, HIGH, REALTIME;
        
        public int getValue() {return ordinal() - 1;}
    }
    
    public static final int MAX_CORES = 512;
    
    public ThreadPlacement {
        cores = Set.copyOf(cores);
        for (int core : cores) {
            if (core < 0 || core >= MAX_CORES) throw new IllegalArgumentException("Invalid CPU core: " + core);
        }
        if (priority == null) throw new IllegalArgumentException("Priority must not be null");
        if (polling < 0 || polling > 100) throw new IllegalArgumentException("Polling must be between 0 and 100");
    }
    
    /** Run on these cores, with llama.cpp's defaults for the rest */
    public static ThreadPlacement onCores(Integer... cores) {
        return new ThreadPlacement(Set.of(cores), false, Priority.NORMAL, 50);
    }
}
