package ffm.llama.speculative;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class NgramDrafterTest {
    
    @Test
    void shouldProposeWhatFollowedTheLastTokens() {
        NgramDrafter drafter = new NgramDrafter(2, 1);
        int[] history = {1, 2, 3, 4, 5, 9, 1, 2};
        assertArrayEquals(new int[]{3, 4, 5}, drafter.draft(history, 3));
        assertArrayEquals(new int[]{3}, drafter.draft(history, 1));
        assertArrayEquals(new int[0], drafter.draft(new int[]{1, 2, 3, 4}, 3));
        // The most recent match wins
        assertArrayEquals(new int[]{8}, drafter.draft(new int[]{1, 2, 7, 1, 2, 8, 1, 2}, 1));
        // Too short a guess is dropped
        assertArrayEquals(new int[0], new NgramDrafter(2, 4).draft(new int[]{1, 2, 3, 1, 2}, 4));
        assertThrows(IllegalArgumentException.class, () -> new NgramDrafter(0, 1));
    }
}
