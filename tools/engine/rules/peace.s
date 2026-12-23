# The AI's jobs: whether two players keep out of each other's loyalty is found out once per round of jobs.
#
# Loyalty is added up over all players for every tile that could get a city, and four times for each player the rules
# ask the same question about two players (114F00: one is the other's vassal or ally in this sense), each time going
# through all players and their treaties. While a round of jobs runs the world does not change (see round_yields.s),
# so the first answer for two players is right for the whole round.
#
# DATA (see path_tiles.s): at 140 the number of the round that runs (0: none), at 300000 a table with 4 bytes for each
# two players: number of the round * 2 + answer.
far

# ecx, edx: the players. Answer in al

at 114F00 4889742410

    movabs r11,DATA
    mov r10d,[r11+0x140]
    test r10d,r10d
    jz 9f                                # not in a round
    cmp ecx,0x40
    jae 9f
    cmp edx,0x40
    jae 9f
    mov eax,ecx
    shl eax,6
    add eax,edx
    movabs r11,DATA+0x300000
    lea r11,[r11+rax*4]
    mov eax,[r11]
    add r10d,r10d
    xor eax,r10d
    cmp eax,1
    ja 1f
    ret                                  # known
1:  push rbx
    push rsi
    sub rsp,0x28
    mov rbx,r11
    mov esi,r10d
    call 8f
    movzx ecx,al
    or ecx,esi
    mov [rbx],ecx
    add rsp,0x28
    pop rsi
    pop rbx
    ret
8:
9:  mov [rsp+0x10],rsi                   # the original instruction
    jmp {114F05}
